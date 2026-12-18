# -*- coding: utf-8 -*-
"""База знаний (RAG): поиск по индексу + ответ GPT строго по найденному.

Индекс строится офлайн скриптами scripts/crawl_docs.py + scripts/build_index.py
(файлы data/kb_meta.json, data/kb_vecs.npy). Здесь — только рантайм:
embed запроса -> косинусный топ-k -> ответ GPT с ссылками на источники.
"""
import os
import json
import logging
import threading

import numpy as np
import requests

log = logging.getLogger("gupdate")
BASE = os.path.dirname(os.path.realpath(__file__))
META_PATH = os.path.join(BASE, "data", "kb_meta.json")
VECS_PATH = os.path.join(BASE, "data", "kb_vecs.npy")
EMBED_MODEL = "text-embedding-3-small"
# gpt-4o і gpt-4o-mini OpenAI вимикає в API 14.01.2027, рекомендована заміна -
# gpt-6-luna. Вона ж дешевша: $0.10 / $0.50 за 1M токенів (gpt-4o-mini $0.15 / $0.60).
DEFAULT_CHAT_MODEL = "gpt-6-luna"
SMALL_MODEL = os.getenv("KB_SMALL_MODEL", "").strip() or DEFAULT_CHAT_MODEL
TRANSLATE_MODEL = SMALL_MODEL
RERANK_MODEL = SMALL_MODEL
# Поиск и по оригиналу (укр. — держит qa-базу), и по англ. перефразу (поднимает
# англоязычные доки Google), max-pool скоров. Закрывает кросс-язычный разрыв.
QUERY_FUSION = os.getenv("QUERY_FUSION", "on").strip().lower() in ("1", "true", "on", "yes")
# Реранкинг: из большого пула кандидатов малая модель отбирает реально релевантные
# (убивает qa-шум, что набирает высокий косинус, но не по теме).
RERANK = os.getenv("RERANK", "on").strip().lower() in ("1", "true", "on", "yes")
POOL_DOC, POOL_QA = 16, 8   # кандидаты на реранкинг
KEEP = 8                    # сколько кусков в финальный контекст

_meta = None
_vecs = None
_is_doc = None
_lock = threading.Lock()

# сколько берём в контекст: куски самих доков Google + объяснения из базы вопросов.
# Доки даём приоритет (авторитетный первоисточник), иначе короткие qa-объяснения
# забивают выдачу і профільний док не потрапляє в контекст.
N_DOC = 7
N_QA = 3
# порог релевантности: ниже него — честный отказ, а не догадка (откалиброван так,
# что все профильные SEO-вопросы проходят, а офтоп вроде «рецепт борщу» отсекается)
MIN_SCORE = 0.33

# фразы, по которым распознаём «отказ» — тогда не показываем ссылки-источники
REFUSAL_MARKERS = ("немає чіткої відповіді", "немає прямої відповіді",
                   "поза рекомендаціями", "немає відповіді", "не містить",
                   "відсутня інформація", "немає інформації")


def available():
    """Есть ли индекс на диске (фича включается только при его наличии)."""
    return os.path.exists(META_PATH) and os.path.exists(VECS_PATH)


def _load():
    """Ленивая загрузка индекса. Потокобезопасно (eval гоняет answer в пуле):
    double-checked locking; _is_doc включён в guard и публикуется не позже _meta/_vecs."""
    global _meta, _vecs, _is_doc
    if _meta is None or _vecs is None or _is_doc is None:
        with _lock:
            if _meta is None or _vecs is None or _is_doc is None:
                meta = json.load(open(META_PATH, encoding="utf-8"))
                vecs = np.load(VECS_PATH)
                _is_doc = np.array([m.get("kind") == "doc" for m in meta])
                _meta, _vecs = meta, vecs  # публикуем последними
                log.info("KB завантажено: %d елементів", len(meta))
    return _meta, _vecs


def _key():
    return os.getenv("OPENAI_API_KEY", "").strip()


def answer_model():
    return os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_CHAT_MODEL


def chat(payload, timeout=60, key=None):
    """POST /v1/chat/completions -> текст відповіді.

    temperature у моделей GPT-5 і новіших працює лише з reasoning_effort="none",
    а gpt-4o / gpt-4.1 параметра reasoning_effort не знають. Тому додаємо його
    тільки новим моделям. Якщо API все одно відхилить ці параметри (400),
    повторюємо запит без них, із налаштуваннями моделі за замовчуванням."""
    payload = dict(payload)
    if "temperature" in payload and not payload["model"].startswith(("gpt-3", "gpt-4")):
        payload.setdefault("reasoning_effort", "none")
    headers = {"Authorization": f"Bearer {key or _key()}",
               "Content-Type": "application/json"}
    url = "https://api.openai.com/v1/chat/completions"
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if r.status_code == 400:
        msg = r.text.lower()
        bad = [k for k in ("temperature", "reasoning_effort") if k in payload and k in msg]
        if bad:
            log.warning("OpenAI відхилив %s для %s - повторюю без них",
                        ", ".join(bad), payload["model"])
            payload.pop("temperature", None)
            payload.pop("reasoning_effort", None)
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _embed(text):
    r = requests.post(
        "https://api.openai.com/v1/embeddings",
        headers={"Authorization": f"Bearer {_key()}",
                 "Content-Type": "application/json"},
        json={"model": EMBED_MODEL, "input": [text[:8000]]},
        timeout=60,
    )
    r.raise_for_status()
    v = np.array(r.json()["data"][0]["embedding"], dtype="float32")
    return v / (np.linalg.norm(v) + 1e-9)


def _translate_query(q):
    """UA/RU-вопрос -> английский поисковый запрос + ключевики (для матчинга англ.
    доков Google). При ошибке вернёт '' и поиск пойдёт только по оригиналу."""
    try:
        return chat({"model": TRANSLATE_MODEL, "temperature": 0,
                     "messages": [{"role": "user", "content":
                         "Translate this SEO question to a concise English search "
                         "query and add 3-5 key English SEO terms. One line, no "
                         f"quotes:\n{q}"}]}, timeout=30)
    except Exception as e:  # noqa: BLE001
        log.warning("Query-translate помилка: %s", e)
        return ""


def search(query, k=6):
    """Простой топ-k (для отладки/тестов)."""
    meta, vecs = _load()
    q = _embed(query)
    scores = vecs @ q
    idx = np.argsort(-scores)[:k]
    return [(meta[i], float(scores[i])) for i in idx]


def hybrid_search(query, n_doc=N_DOC, n_qa=N_QA):
    """Гибрид: топ кусков доков Google + топ объяснений из базы. Так авторитетный
    первоисточник всегда попадает в контекст, а не тонет под короткими qa."""
    meta, vecs = _load()
    scores = vecs @ _embed(query)
    if QUERY_FUSION:
        en = _translate_query(query)
        if en:
            # max-pool: оригинал держит укр. qa, англ. перефраз поднимает доки Google
            scores = np.maximum(scores, vecs @ _embed(en))
    # маски предполагают, что в индексе >= n_doc доков и >= n_qa qa (сейчас 2435/8200).
    # На всякий случай отбрасываем -1.0-заполнители (если items одного вида < N) и дубли.
    doc_scores = np.where(_is_doc, scores, -1.0)
    qa_scores = np.where(~_is_doc, scores, -1.0)
    doc_idx = np.argsort(-doc_scores)[:n_doc]
    qa_idx = np.argsort(-qa_scores)[:n_qa]
    seen, hits = set(), []
    # індекс може бути лише з документації (без бази пояснень): заповнювачі -1.0
    # іншого виду не беремо
    for i, masked in [(int(i), doc_scores) for i in doc_idx] + \
                     [(int(i), qa_scores) for i in qa_idx]:
        if masked[i] < -0.999 or i in seen:
            continue
        seen.add(i)
        hits.append((meta[i], float(scores[i])))
    hits.sort(key=lambda x: -x[1])
    return hits


def _rerank(query, cands, keep=KEEP):
    """Малая модель выбирает из пула кандидатов реально релевантные вопросу куски,
    отбрасывая высокоскоринговый, но не по теме qa-шум. При ошибке — топ по скору."""
    snippets = "\n".join(f"[{i}] {m['text'][:280]}" for i, (m, s) in enumerate(cands))
    prompt = (
        f"Питання: {query}\n\n"
        "Нижче пронумеровані фрагменти з бази знань. Обери до "
        f"{keep} фрагментів, які НАЙКРАЩЕ і найбільш ПРЯМО відповідають саме на це "
        "питання; нерелевантні (про інші теми) відкинь. Поверни ЛИШЕ JSON-обʼєкт "
        '{"ids": [номери, від найрелевантнішого]}.\n\n' + snippets
    )
    try:
        ids = json.loads(chat({"model": RERANK_MODEL, "temperature": 0,
                               "response_format": {"type": "json_object"},
                               "messages": [{"role": "user", "content": prompt}]},
                              timeout=45)).get("ids", [])
        order = [cands[i] for i in ids if isinstance(i, int) and 0 <= i < len(cands)]
        if order:
            return order[:keep]
    except Exception as e:  # noqa: BLE001
        log.warning("Rerank помилка (беру топ по скору): %s", e)
    return cands[:keep]


def answer(query):
    """Возвращает (текст_ответа, [ссылки]) или (None, []) если нет ключа/индекса."""
    if not _key() or not available():
        return None, []
    try:
        # большой пул кандидатов -> порог -> реранкинг отбирает релевантные
        hits = hybrid_search(query, n_doc=POOL_DOC, n_qa=POOL_QA)
    except Exception as e:  # noqa: BLE001
        log.warning("KB search помилка: %s", e)
        return None, []

    # отсекаем нерелевантное (порог откалиброван против офтопа)
    hits = [(m, s) for m, s in hits if s > MIN_SCORE]
    if not hits:
        return ("На жаль, у базі немає відповіді на це питання. "
                "Спробуйте переформулювати або уточнити.", [])

    # реранкинг: из пула оставляем реально релевантные (убирает qa-шум наверху)
    if RERANK and len(hits) > KEEP:
        hits = _rerank(query, hits, KEEP)
    else:
        hits = hits[:KEEP]

    context = []
    for i, (m, s) in enumerate(hits, 1):
        # полный текст чанка (он и так <=1200 симв; усечение резало 92% доков ни за что)
        context.append(f"[{i}] (джерело: {m['source_url']})\n{m['text']}")

    # ссылки для показа: сначала первоисточники-доки Google, потом qa
    sources = []
    for want_doc in (True, False):
        for m, s in hits:
            u = m["source_url"]
            if u and (m["kind"] == "doc") == want_doc and u not in sources:
                sources.append(u)

    prompt = (
        "Ти — асистент для SEO-спеціалістів. ВІДПОВІДАЙ ЗАВЖДИ УКРАЇНСЬКОЮ МОВОЮ, "
        "незалежно від того, якою мовою поставлене питання (навіть якщо питання "
        "російською чи англійською — відповідь має бути українською). Відповідай "
        "коротко і практично, спираючись ЛИШЕ на наведений нижче контекст з "
        "документації Google та бази знань. НЕ вигадуй фактів поза контекстом. "
        "Передавай рекомендації ТОЧНО так, як вони сформульовані в джерелі — не "
        "підсилюй, не узагальнюй і не додавай деталей, яких немає в контексті "
        "(напр., якщо джерело каже «використайте sitemap, щоб Google знайшов ваші "
        "товари», не перетворюй це на «додайте всі URL пагінації в sitemap»). "
        "Якщо в питанні закладена хибна або застаріла теза (напр. «оскільки Google "
        "рекомендує X...»), коротко виправ її, а не погоджуйся мовчки. "
        "Якщо в контексті трапляється текст англійською — переклади його "
        "українською, не цитуй дослівно англійською. "
        "Якщо в питанні просять приклад або це питання «як зробити» — додай "
        "короткий ілюстративний приклад коду (HTML/тег), що демонструє рекомендації, "
        "ЯКІ прямо підтверджені контекстом (напр. self-canonical "
        "<link rel=\"canonical\" href=\"...\">, навігаційні <a href> посилання). "
        "Приклад може бути синтетичним (example.com), але мусить бути ТЕХНІЧНО "
        "КОРЕКТНИМ і не суперечити джерелу. Якщо рекомендація не підтверджена "
        "контекстом або ти не впевнений у коректності прикладу — НЕ додавай його "
        "(краще без прикладу, ніж з хибним). НЕ вигадуй нових фактів. "
        "Якщо в контексті немає прямої відповіді — так і напиши: що в офіційній "
        "документації Google немає чіткої відповіді на це питання (і, якщо це "
        "доречно, що тема може бути поза рекомендаціями Google). НЕ використовуй "
        "канцелярську фразу «у наданому контексті». Без markdown-зірочок.\n\n"
        f"Питання: {query}\n\nКонтекст:\n" + "\n\n".join(context)
    )
    try:
        text = chat({"model": answer_model(),
                     "messages": [{"role": "user", "content": prompt}],
                     "temperature": 0}, timeout=90)
    except Exception as e:  # noqa: BLE001
        log.warning("KB answer помилка: %s", e)
        return None, []

    # необязательный verification pass (KB_VERIFY=on) — максимальная строгость,
    # ценой +1 запроса и чуть большей осторожности ответов. По умолчанию выкл:
    # дешёвые меры (temperature=0, строгий grounding-промпт, doc-first, abstain)
    # и так дают ответы без реальных галлюцинаций.
    if os.getenv("KB_VERIFY", "off").strip().lower() in ("1", "true", "on", "yes"):
        text = _verify(query, text, "\n\n".join(context))
    # при отказе не показываем ссылки-источники (иначе «Джерела» под «немає відповіді»
    # выглядят так, будто Google-док по теме всё-таки нашёлся)
    if any(m in text.lower() for m in REFUSAL_MARKERS):
        return text, []
    return text, sources[:3]


VERIFY_MODEL = SMALL_MODEL


def _verify(query, draft, context_text):
    """Сверяет черновой ответ с контекстом и переписывает, убирая/смягчая всё, чего
    нема в джерелах. Антигалюцинаційний прохід. При помилці — вертає чернетку."""
    prompt = (
        "Ти — обережний редактор-фактчекер. Нижче КОНТЕКСТ (витяги з документації "
        "Google) і ЧЕРНЕТКА відповіді українською. Твоя мета — ЗБЕРЕГТИ відповідь "
        "максимально повною і корисною, виправивши ТІЛЬКИ фактичні проблеми:\n"
        "- видали або помʼякши твердження, які ПІДСИЛЮЮТЬ/спотворюють джерело чи "
        "додають конкретні деталі, яких немає в контексті (напр. перетворення "
        "«sitemap, щоб Google знайшов товари» на «додайте всі URL пагінації в "
        "sitemap»);\n"
        "- виправ твердження, що суперечать контексту.\n"
        "НЕ скорочуй коректні, обґрунтовані пункти і НЕ перетворюй відповідь на "
        "відмову, якщо в ній є корисна обґрунтована інформація. Збережи українську "
        "мову. Поверни ЛИШЕ фінальний текст відповіді, без коментарів.\n\n"
        f"ПИТАННЯ: {query}\n\nКОНТЕКСТ:\n{context_text}\n\nЧЕРНЕТКА:\n{draft}"
    )
    try:
        return chat({"model": VERIFY_MODEL,
                     "messages": [{"role": "user", "content": prompt}],
                     "temperature": 0}, timeout=60)
    except Exception as e:  # noqa: BLE001
        log.warning("KB verify помилка (лишаю чернетку): %s", e)
        return draft


if __name__ == "__main__":
    # быстрый тест из консоли:  python kb.py "що таке canonical"
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(BASE, ".env"))
    except ImportError:
        pass
    logging.basicConfig(level=logging.INFO)
    q = " ".join(sys.argv[1:]) or "що таке canonical url"
    print("Питання:", q, "\n")
    ans, src = answer(q)
    print(ans or "(немає відповіді)")
    if src:
        print("\nДжерела:")
        for u in src:
            print(" -", u)
