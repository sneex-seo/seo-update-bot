# -*- coding: utf-8 -*-
"""ОФЛАЙН (раз): строит векторный индекс базы знаний.

Корпус = чанки текстов доков Google (data/docs_pages.jsonl)
       + уникальные объяснения из базы вопросов (data/questions_uk.jsonl).
Эмбеддинги — OpenAI text-embedding-3-small. Результат:
  data/kb_meta.json  — [{id, kind, source_url, title, text}, ...]
  data/kb_vecs.npy   — float32 матрица N x 1536 (нормализованная)

Запуск:  python scripts/build_index.py
"""
import os
import sys
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE, ".env"))
except ImportError:
    pass

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
EMBED_MODEL = "text-embedding-3-small"
HINT_MODEL = "gpt-4o-mini"
DOCS = os.path.join(BASE, "data", "docs_pages.jsonl")
QUESTIONS = os.path.join(BASE, "data", "questions_uk.jsonl")
META_OUT = os.path.join(BASE, "data", "kb_meta.json")
VECS_OUT = os.path.join(BASE, "data", "kb_vecs.npy")
HINTS_CACHE = os.path.join(BASE, "data", "ua_hints.json")

CHUNK = 1200       # символов в чанке дока
OVERLAP = 150
BATCH = 200        # инпутов на один запрос эмбеддингов


def chunk_text(text):
    paras = [p for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 <= CHUNK:
            cur += ("\n" if cur else "") + p
        else:
            if cur:
                chunks.append(cur)
            cur = (cur[-OVERLAP:] + "\n" + p) if cur else p
            while len(cur) > CHUNK:        # очень длинный абзац
                chunks.append(cur[:CHUNK])
                cur = cur[CHUNK - OVERLAP:]
    if cur.strip():
        chunks.append(cur)
    return chunks


def _ua_hint(title, body):
    """UA-подсказка (укр. название темы + укр. ключевики) для англоязычной страницы.
    Прибавляется к эмбеддингу дока, чтобы он всплывал на украинские запросы."""
    prompt = (
        "За назвою та уривком англомовної сторінки документації Google Search "
        "сформуй ОДИН рядок українською: коротка українська назва теми, потім 8-12 "
        "ключових українських SEO-термінів через кому, якими користувач шукав би це "
        "питання. Тільки рядок, без пояснень і лапок.\n\n"
        f"Title: {title}\nУривок: {body[:600]}"
    )
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}",
                 "Content-Type": "application/json"},
        json={"model": HINT_MODEL, "messages": [{"role": "user", "content": prompt}],
              "temperature": 0},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip().replace("\n", " ")


def build_hints(pages):
    """UA-подсказка на КАЖДУЮ страницу (кэш в data/ua_hints.json), параллельно."""
    cache = {}
    if os.path.exists(HINTS_CACHE):
        cache = json.load(open(HINTS_CACHE, encoding="utf-8"))
    missing = [p for p in pages if p["url"] not in cache]
    if missing:
        print(f"UA-підказки: генерую {len(missing)} (кеш: {len(cache)})...")

        def work(p):
            try:
                return p["url"], _ua_hint(p.get("title", ""), p.get("text", ""))
            except Exception as e:  # noqa: BLE001
                print(f"  hint fail {p['url']}: {e}")
                return p["url"], ""
        with ThreadPoolExecutor(max_workers=8) as ex:
            for url, hint in ex.map(work, missing):
                cache[url] = hint
        json.dump(cache, open(HINTS_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    return cache


def build_corpus():
    items = []

    # 1) доки Google -> чанки (embed_text = UA-подсказка + EN-текст; в мете — EN)
    pages = [json.loads(line) for line in open(DOCS, encoding="utf-8")]
    hints = build_hints(pages)
    nd = 0
    for d in pages:
        hint = hints.get(d["url"], "")
        for j, ch in enumerate(chunk_text(d["text"])):
            items.append({
                "id": f"doc::{nd}::{j}",
                "kind": "doc",
                "source_url": d["url"],
                "title": d.get("title", ""),
                "text": ch,
                "embed_text": (f"{hint}\n{ch}" if hint else ch),
            })
        nd += 1
    print(f"Док-чанков: {len(items)} (со {nd} страниц)")

    # 2) база вопросов -> уникальные объяснения (необов'язково: свій файл
    #    data/questions_uk.jsonl у форматі {question_text, explanation, ...})
    seen, nq = set(), 0
    if not os.path.exists(QUESTIONS):
        print("Файлу data/questions_uk.jsonl немає - база лише з документації Google")
    for line in (open(QUESTIONS, encoding="utf-8") if os.path.exists(QUESTIONS) else []):
        q = json.loads(line)
        expl = (q.get("explanation") or "").strip()
        if not expl or len(expl) < 25:
            continue
        key = expl.lower()
        if key in seen:
            continue
        seen.add(key)
        qt = (q.get("question_text") or "").strip()
        body = (f"Питання: {qt}\nПояснення: {expl}" if qt else expl)
        # тематическая «приставка» в эмбеддинг (не в текст ответа): модуль/подмодуль/
        # теги — чтобы qa матчилось по своей теме, а не по обобщённым словам (так
        # объяснение про видео/вакансии перестаёт всплывать на «пагинацию»).
        topic_ctx = " / ".join(filter(None, [q.get("module"), q.get("submodule")]))
        tags = ", ".join(t for t in (q.get("tags") or []) if isinstance(t, str))
        prefix = ". ".join(filter(None, [f"Тема: {topic_ctx}" if topic_ctx else "",
                                         tags]))
        items.append({
            "id": f"q::{q.get('question_id', nq)}",
            "kind": "qa",
            "source_url": q.get("source_ref", ""),
            "title": q.get("topic", "SEO"),
            "text": body,
            "embed_text": (f"{prefix}\n{body}" if prefix else body),
        })
        nq += 1
    print(f"Уникальных объяснений из вопросов: {nq}")
    print(f"ВСЕГО элементов корпуса: {len(items)}")
    return items


def embed_batch(texts):
    r = requests.post(
        "https://api.openai.com/v1/embeddings",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}",
                 "Content-Type": "application/json"},
        json={"model": EMBED_MODEL, "input": texts},
        timeout=120,
    )
    r.raise_for_status()
    data = sorted(r.json()["data"], key=lambda x: x["index"])
    return [d["embedding"] for d in data]


def main():
    if not OPENAI_API_KEY:
        print("Немає OPENAI_API_KEY у .env"); return
    items = build_corpus()
    # эмбеддим embed_text (для доков = UA-подсказка+EN; для qa = укр. текст)
    texts = [it.get("embed_text", it["text"])[:8000] for it in items]

    vecs = []
    t0 = time.time()
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        for attempt in range(4):
            try:
                embs = embed_batch(batch)
                assert len(embs) == len(batch), \
                    f"embedding count mismatch {len(embs)} != {len(batch)} @ {i}"
                vecs.extend(embs)
                break
            except Exception as e:  # noqa: BLE001
                print(f"  батч {i}: помилка ({e}), повтор {attempt+1}/4")
                time.sleep(3 * (attempt + 1))
        else:
            print("Забагато помилок — стоп"); return
        print(f"  ембеддинги: {min(i+BATCH, len(texts))}/{len(texts)}  "
              f"({int(time.time()-t0)}с)")

    assert len(vecs) == len(items), f"vec/meta mismatch {len(vecs)} != {len(items)}"
    arr = np.array(vecs, dtype="float32")
    arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)  # нормализуем
    np.save(VECS_OUT, arr)
    meta = [{k: it[k] for k in ("id", "kind", "source_url", "title", "text")}
            for it in items]
    json.dump(meta, open(META_OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"Готово: {arr.shape[0]} векторів x {arr.shape[1]} -> {VECS_OUT}")
    print(f"Мета -> {META_OUT}")


if __name__ == "__main__":
    main()
