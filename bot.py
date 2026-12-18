#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Google Search Status -> Telegram бот.

Мониторит https://status.search.google.com/incidents.json раз в N часов и:
  * когда Google заранее анонсирует апдейт - шлёт 🟡 «Анонс» (раскатка ещё не идёт);
  * когда стартует апдейт (broad core / spam / др.) - шлёт 🔴 «Старт» с описанием,
    сроком раскатки со слов Google и (опционально) AI-анализом;
  * когда апдейт завершился - шлёт 🟢, сколько длился и как анализировать;
  * сбои Crawling / Indexing / Serving - отдельным ⚠️/✅, это не апдейты.

Бот ПОДПИСОЧНЫЙ: он не постит ни в какие фиксированные чаты, а шлёт только тем,
кто нажал /start. Никакого TELEGRAM_CHAT_ID нет.

Запуск:
  python bot.py            # бесконечный цикл, проверка раз в POLL_MINUTES минут (по умолч. 30)
  python bot.py --once     # одна проверка и выход (для Планировщика задач)
  python bot.py --test     # отправить тестовое сообщение всем подписчикам
  python bot.py --send "Текст"   # вручную разослать сообщение всем подписчикам
"""

import os
import re
import sys
import json
import time
import html
import logging
from datetime import date, datetime, timezone

import requests

import kb  # база знаний (RAG): свободный вопрос -> ответ по докам Google

# Windows-консоль часто cp1252 - кирилиця/укр. в логах інакше падає
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# Усі шляхи рахуються від каталогу скрипта (realpath - на випадок симлінків,
# напр. на PythonAnywhere), а не від поточної робочої директорії.
BASE_DIR = os.path.dirname(os.path.realpath(__file__))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Конфиг
# ---------------------------------------------------------------------------
# Куди писати state/лог. За замовч. - поряд зі скриптом; можна перевизначити
# через DATA_DIR у .env (зручно, якщо на хостингу каталог скрипта не для запису).
DATA_DIR = os.path.realpath(os.getenv("DATA_DIR", "").strip() or BASE_DIR)
try:
    os.makedirs(DATA_DIR, exist_ok=True)
except OSError:
    DATA_DIR = BASE_DIR
STATE_FILE = os.path.join(DATA_DIR, "state.json")
INCIDENTS_URL = "https://status.search.google.com/incidents.json"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o").strip()


def _poll_minutes():
    """Як часто перевіряти статус Google, хвилин: POLL_MINUTES, за замовч. 30.
    POLL_HOURS - стара назва (годин), ще читається, якщо POLL_MINUTES не задано.
    Не частіше ніж раз на 5 хвилин."""
    raw_m = os.getenv("POLL_MINUTES", "").strip()
    raw_h = os.getenv("POLL_HOURS", "").strip()
    minutes = float(raw_m) if raw_m else float(raw_h) * 60 if raw_h else 30.0
    return max(5.0, minutes)


POLL_MINUTES = _poll_minutes()
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "90"))
# Админы (chat_id через запятую в .env) - им доступны /check, /announce, /stats
ADMIN_IDS = [c.strip() for c in os.getenv("ADMIN_IDS", "").split(",") if c.strip()]
# Додавати окремий AI-блок під шаблоном (за замовч. вимкнено - шле чистий шаблон)
AI_ANALYSIS = os.getenv("AI_ANALYSIS", "off").strip().lower() in ("1", "true", "on", "yes")
# Ліміти Q&A проти зловживань/вартості OpenAI (на чат за годину; глобально за добу)
QA_PER_HOUR = int(os.getenv("QA_PER_HOUR", "12"))
QA_PER_DAY = int(os.getenv("QA_PER_DAY", "500"))

_handlers = [logging.StreamHandler(sys.stdout)]
try:
    _handlers.append(logging.FileHandler(os.path.join(DATA_DIR, "bot.log"),
                                         encoding="utf-8"))
except OSError:
    pass  # каталог недоступний для запису - лишаємось тільки з консоллю
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=_handlers,
)
log = logging.getLogger("gupdate")


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------
def parse_dt(value):
    """ISO-строка -> aware datetime (UTC) или None."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def fmt_duration(begin, end):
    """Человекочитаемая длительность между двумя datetime."""
    if not begin or not end:
        return "невідомо"
    delta = end - begin
    total_minutes = int(delta.total_seconds() // 60)
    days, rem = divmod(total_minutes, 60 * 24)
    hours, minutes = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days} дн.")
    if hours:
        parts.append(f"{hours} год.")
    if minutes and not days:
        parts.append(f"{minutes} хв.")
    return " ".join(parts) or "менше години"


def fmt_date(dt):
    return dt.strftime("%d.%m.%Y %H:%M UTC") if dt else "-"


UA_MONTHS_GEN = [
    "", "січня", "лютого", "березня", "квітня", "травня", "червня",
    "липня", "серпня", "вересня", "жовтня", "листопада", "грудня",
]


def ukr_date(dt):
    """27 -> '27 березня 2026 року' (родовий відмінок місяця)."""
    if not dt:
        return "-"
    return f"{dt.day} {UA_MONTHS_GEN[dt.month]} {dt.year} року"


def to_pacific(dt):
    """aware UTC -> aware US/Pacific (з урахуванням DST) або None."""
    if not dt:
        return None
    try:
        from zoneinfo import ZoneInfo
        return dt.astimezone(ZoneInfo("America/Los_Angeles"))
    except Exception:  # noqa: BLE001 (tzdata може бути відсутня)
        return None


def start_line(begin):
    """Дата для повідомлень: '10 листопада 2026 року (10:06 за US/Pacific)'."""
    pac = to_pacific(begin)
    if pac:
        return f"{ukr_date(pac)} ({pac.strftime('%H:%M')} за US/Pacific)"
    return ukr_date(begin)


def update_kind(desc):
    """Грубая классификация по названию инцидента."""
    d = (desc or "").lower()
    if "core" in d:
        return "broad core update"
    if "spam" in d:
        return "spam update"
    if "review" in d:
        return "reviews update"
    if "helpful" in d:
        return "helpful content update"
    if "discover" in d:
        return "discover update"
    return "ranking update"


# ---------------------------------------------------------------------------
# Фаза інциденту: анонс / розгортання / завершено
# ---------------------------------------------------------------------------
# Google іноді заздалегідь анонсує апдейт (December 2026 core update: запис
# «Preannounced ... scheduled to be released in December 2026»). Інцидент на
# статус-сторінці з'являється одразу, без end, і старі версії бота сприймали
# анонс як старт. Старт = перший запис «Released ...» / «began rolling out».
_RELEASE_RX = re.compile(
    r"^\s*(?:we\s+)?(?:released|began|started|launched)\b"
    r"|\b(?:began|started|is\s+now|are\s+now)\s+rolling\s+out\b"
    r"|\brollout\s+(?:has\s+)?(?:started|begun|began)\b",
    re.I)
_PREANNOUNCE_RX = re.compile(
    r"pre-?announc|scheduled\s+to\s+(?:be\s+)?release|will\s+(?:be\s+)?release"
    r"|will\s+(?:begin|start)\s+rolling\s+out",
    re.I)

UA_MONTHS_LOC = [
    "", "січні", "лютому", "березні", "квітні", "травні", "червні",
    "липні", "серпні", "вересні", "жовтні", "листопаді", "грудні",
]
EN_MONTHS = ["january", "february", "march", "april", "may", "june", "july",
             "august", "september", "october", "november", "december"]


def _updates(incident):
    """Записи інциденту за часом (від старших до новіших)."""
    return sorted(incident.get("updates") or [],
                  key=lambda u: u.get("when") or u.get("created") or "")


def is_ranking(incident):
    """Апдейт алгоритмів (Ranking) чи збій сервісу (Crawling/Indexing/Serving)."""
    return (incident.get("service_name") or "Ranking").strip().lower() == "ranking"


def release_update(incident):
    """Перший запис про фактичний старт розгортання або None."""
    for u in _updates(incident):
        if _RELEASE_RX.search(u.get("text") or ""):
            return u
    return None


def was_preannounced(incident):
    return any(_PREANNOUNCE_RX.search(u.get("text") or "")
               for u in _updates(incident))


def phase(incident):
    """'announced' - анонсовано, розгортання ще не почалося;
    'rolling_out' - іде; 'ended' - завершено."""
    if incident.get("end"):
        return "ended"
    if release_update(incident) is None and was_preannounced(incident):
        return "announced"
    return "rolling_out"


# «Released the December 2026 core update on December 2, 2026.» - дата старту
# прямо в тексті. Google буває публікує такий запис заднім числом: December 2026
# core update розгортався з 2 грудня, а запис з'явився лише 16 грудня.
_STATED_DATE_RX = re.compile(
    r"\bon\s+(" + "|".join(m.capitalize() for m in EN_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})",
    re.I)


def stated_release_date(incident):
    """Дата старту, названа в тексті запису «Released ... on <Month> <day>, <year>»,
    або None, якщо Google її не вказав."""
    u = release_update(incident)
    m = _STATED_DATE_RX.search((u or {}).get("text") or "")
    if not m:
        return None
    try:
        return date(int(m.group(3)), EN_MONTHS.index(m.group(1).lower()) + 1,
                    int(m.group(2)))
    except ValueError:
        return None


def _pacific_date(dt):
    pac = to_pacific(dt)
    return (pac or dt).date() if dt else None


def rollout_start(incident):
    """Фактичний старт. Якщо Google назвав дату в записі «Released ... on <дата>»,
    беремо її (північ за US/Pacific). Інакше без анонсу - begin інциденту (як на
    статус-сторінці), після анонсу - час запису «Released ...», бо begin = анонс."""
    d = stated_release_date(incident)
    if d:
        midnight = datetime(d.year, d.month, d.day)
        try:
            from zoneinfo import ZoneInfo
            return midnight.replace(tzinfo=ZoneInfo("America/Los_Angeles")) \
                .astimezone(timezone.utc)
        except Exception:  # noqa: BLE001 (tzdata може бути відсутня)
            return midnight.replace(tzinfo=timezone.utc)
    u = release_update(incident) if was_preannounced(incident) else None
    if u:
        dt = parse_dt(u.get("when") or u.get("created"))
        if dt:
            return dt
    return parse_dt(incident.get("begin"))


def release_reported_late(incident):
    """Дата (US/Pacific), коли Google опублікував запис про старт, якщо це сталося
    пізніше названої в ньому дати старту; інакше None."""
    d = stated_release_date(incident)
    u = release_update(incident)
    if not d or not u:
        return None
    reported = _pacific_date(parse_dt(u.get("when") or u.get("created")))
    return reported if reported and reported > d else None


def start_text(incident):
    """Рядок «Початок» для апдейту. Дата з тексту Google - без години (її Google
    не називає) і з поміткою, якщо про старт повідомили заднім числом."""
    d = stated_release_date(incident)
    if not d:
        return start_line(rollout_start(incident))
    line = ukr_date(d)
    late = release_reported_late(incident)
    if late:
        line += f" (Google повідомив лише {late.day} {UA_MONTHS_GEN[late.month]})"
    return line


def rollout_duration(incident):
    """Тривалість розгортання до end. Якщо старт відомий лише як дата, рахуємо
    календарні дні за US/Pacific, без вигаданих годин."""
    end = parse_dt(incident.get("end"))
    d = stated_release_date(incident)
    if d and end:
        days = (_pacific_date(end) - d).days
        return f"{days} дн." if days > 0 else "менше доби"
    return fmt_duration(rollout_start(incident), end)


def announce_time(incident):
    for u in _updates(incident):
        if _PREANNOUNCE_RX.search(u.get("text") or ""):
            return parse_dt(u.get("when") or u.get("created"))
    return parse_dt(incident.get("begin"))


_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
              "five": 5, "six": 6}
_UNIT_FORMS = {  # (1, 2-4, 5+ / родовий однини, родовий множини)
    "day": ("день", "дні", "днів", "дня", "днів"),
    "week": ("тиждень", "тижні", "тижнів", "тижня", "тижнів"),
    "month": ("місяць", "місяці", "місяців", "місяця", "місяців"),
}


def rollout_estimate(incident):
    """Скільки триватиме розгортання - зі слів Google, українською.
    'may take up to 2 weeks' -> 'до 2 тижнів'; 'a few days' -> 'кілька днів'.
    None, якщо Google не вказав."""
    rx = re.compile(r"(?:may|could|will|should|is\s+expected\s+to|expected\s+to)\s+take\s+"
                    r"(up\s+to\s+|about\s+|around\s+|approximately\s+)?"
                    r"(a\s+few|several|a|an|one|two|three|four|five|six|\d+)\s+"
                    r"(day|week|month)s?", re.I)
    for u in _updates(incident):
        m = rx.search(u.get("text") or "")
        if not m:
            continue
        qual = (m.group(1) or "").strip().lower()
        n_raw = re.sub(r"\s+", " ", m.group(2).lower())
        one, few, many, gen1, genm = _UNIT_FORMS[m.group(3).lower()]
        if n_raw in ("a few", "several"):
            return f"кілька {genm}"
        n = int(n_raw) if n_raw.isdigit() else _NUM_WORDS[n_raw]
        if qual:  # «до» / «близько» + родовий відмінок
            prefix = "до" if qual.startswith("up") else "близько"
            return f"{prefix} {gen1}" if n == 1 else f"{prefix} {n} {genm}"
        if n == 1:
            return f"1 {one}"
        return f"{n} {few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many}"
    return None


def scheduled_for(incident):
    """'scheduled to be released in December 2026' -> 'у грудні 2026 року'."""
    rx = re.compile(r"scheduled\s+to\s+(?:be\s+)?released?\s+(?:in|on|by)\s+"
                    r"([A-Za-z]+)\s+(?:(\d{1,2}),?\s+)?(\d{4})", re.I)
    for u in _updates(incident):
        m = rx.search(u.get("text") or "")
        if m and m.group(1).lower() in EN_MONTHS:
            month = EN_MONTHS.index(m.group(1).lower()) + 1
            if m.group(2):
                return f"{int(m.group(2))} {UA_MONTHS_GEN[month]} {m.group(3)} року"
            return f"у {UA_MONTHS_LOC[month]} {m.group(3)} року"
    return None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
def _default_state():
    return {"seen": {}, "initialized": False, "subscribers": {}, "update_offset": 0}


def load_state():
    state = _default_state()
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state.update(json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Не зміг прочитати state.json (%s), починаю заново", e)
    # підстраховка на старі state.json без нових ключів
    state.setdefault("subscribers", {})
    state.setdefault("update_offset", 0)
    return state


def get_targets(state):
    """Цілі розсилки = ЛИШЕ підписники (/start). Бот не постить у жодні фікс. чати."""
    return list(state.get("subscribers", {}))


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATE_FILE)


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
def tg_api(method, **params):
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN не задано в .env")
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    # для long-poll getUpdates HTTP-timeout має перевищувати telegram-timeout
    http_timeout = max(30, int(params.get("timeout", 0)) + 10)
    r = requests.post(url, data=params, timeout=http_timeout)
    try:
        data = r.json()
    except ValueError:  # не-JSON (502/429-сторінка шлюзу) - чистий RuntimeError
        raise RuntimeError(f"Telegram {method} non-JSON HTTP {r.status_code}: "
                           f"{r.text[:200]!r}")
    if not data.get("ok"):
        raise RuntimeError(f"Telegram {method} error: {data}")
    return data["result"]


# постійні помилки Telegram, після яких чат можна авто-відписати
_DEAD_MARKERS = ("bot was blocked", "chat not found", "user is deactivated",
                 "bot was kicked", "deactivated", "forbidden", "have no rights")


def send_message(text, chat_ids=None):
    """Шлёт сообщение получателям. Возвращает (delivered, dead_ids).

    Каждый получатель отправляется в своём try/except - один заблокировавший бота
    подписчик НЕ срывает рассылку остальным (иначе были бы дубли и «голодание»
    подписчиков ниже по списку). Постоянно недоступные чаты возвращаются в dead_ids
    для авто-отписки вызывающим кодом. Подписочный бот: в фикс. чаты не постит.
    """
    targets = chat_ids if chat_ids is not None else []
    if not targets:
        log.info("Немає кому слати (0 підписників) - пропуск.")
        return 0, []
    limit = 4000
    chunks = [text[i:i + limit] for i in range(0, len(text), limit)] or [text]
    delivered, dead = 0, []
    for chat_id in targets:
        try:
            for chunk in chunks:
                tg_api("sendMessage", chat_id=chat_id, text=chunk,
                       parse_mode="HTML", disable_web_page_preview="true")
            delivered += 1
            log.info("Відправлено в чат %s (%d символів)", chat_id, len(text))
        except RuntimeError as e:  # noqa: BLE001
            log.warning("Не вдалося доставити %s: %s", chat_id, e)
            if any(m in str(e).lower() for m in _DEAD_MARKERS):
                dead.append(str(chat_id))
    return delivered, dead


def _prune_dead(dead, state):
    """Удаляет недоступные (заблокировавшие/удалённые) чаты из подписчиков."""
    if not dead:
        return
    subs = state.get("subscribers", {})
    for cid in dead:
        if subs.pop(str(cid), None) is not None:
            log.info("Авто-відписка (недоступний чат): %s", cid)


def _broadcast(msg, state):
    """Рассылает msg текущим подписчикам, прунит мёртвые чаты. Возвращает True,
    если можно помечать notified (доставлено хоть кому-то ИЛИ слать некому).
    Берёт получателей из state КАЖДЫЙ раз - авто-исключает уже отписанных."""
    targets = get_targets(state)
    delivered, dead = send_message(msg, chat_ids=targets)
    _prune_dead(dead, state)
    return delivered > 0 or not targets


def _is_admin(cid):
    return str(cid) in ADMIN_IDS


# ---------------------------------------------------------------------------
# OpenAI (анализ)
# ---------------------------------------------------------------------------
def gpt_analysis(incident, history):
    """Возвращает текст AI-анализа (укр.) или None, если ключа нет/ошибка."""
    if not OPENAI_API_KEY:
        return None

    desc = incident.get("external_desc", "")
    kind = update_kind(desc)
    updates_text = "\n".join(
        f"- {u.get('text', '')}" for u in incident.get("updates", [])
    )

    hist_lines = []
    for h in history[:8]:
        b = parse_dt(h.get("begin"))
        e = parse_dt(h.get("end"))
        dur = fmt_duration(b, e) if e else "ще тривав"
        hist_lines.append(f"- {h.get('external_desc')}: {fmt_date(b)} → тривав {dur}")
    hist_text = "\n".join(hist_lines) or "немає даних"

    core_note = ""
    if kind == "broad core update":
        core_note = (
            "Оскільки це broad core update, додай: роботу над сайтом не зупиняти, але "
            "записувати дати змін, щоб відрізнити їхній ефект від апдейту; орієнтуватися на E-E-A-T "
            "і досвід із перших рук. "
        )

    prompt = (
        "Ти - досвідчений SEO-спеціаліст. Google щойно розпочав апдейт пошукових "
        "алгоритмів. Напиши коротко (4-7 речень) українською мовою ПОРАДИ ДЛЯ "
        "SEO-фахівців (не для клієнтів, без маркетингових фраз): що це за апдейт, "
        "що конкретно перевірити на сайтах і як аналізувати наслідки. Пиши по суті, "
        "технічно, без води, без markdown-зірочок.\n"
        f"{core_note}\n"
        f"Тип апдейту: {kind}\n"
        f"Назва: {desc}\n"
        f"Офіційні апдейти статусу:\n{updates_text}\n\n"
        f"Історія попередніх апдейтів Google (для контексту тривалості):\n{hist_text}\n"
    )

    try:
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": OPENAI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.5,
            },
            timeout=90,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:  # noqa: BLE001
        log.warning("GPT-аналіз не вдався: %s", e)
        return None


# ---------------------------------------------------------------------------
# Сообщения
# ---------------------------------------------------------------------------
CORE_DOC = "https://developers.google.com/search/docs/appearance/core-updates"
SPAM_DOC = "https://developers.google.com/search/docs/appearance/spam-updates"


def _intro_line(kind):
    return {
        "broad core update": "Що це: широке оновлення основних систем ранжування. "
            "Google переоцінює контент по всьому вебу, а не карає окремі сайти: "
            "просідання не означає «штраф», просто інші сторінки стали відповідати "
            "на запит краще.",
        "spam update": "Що це: покращення антиспам-систем Google (зокрема SpamBrain). "
            "Зачіпає сайти, що порушують spam-політики, а не переоцінює якість "
            "контенту загалом.",
        "reviews update": "Що це: оновлення оцінки якості оглядів, відгуків і "
            "рекомендаційного контенту.",
        "helpful content update": "Що це: оцінка корисності контенту - наскільки "
            "він зроблений для людей, а не для пошукової системи.",
        "discover update": "Що це: оновлення алгоритмів Google Discover - стрічки "
            "рекомендацій. Звичайна видача пошуку від нього не змінюється.",
    }.get(kind, "Що це: оновлення алгоритмів ранжування Google.")


def _advice_block(kind):
    """Поради за типом апдейту - за офіційною довідкою Google (CORE_DOC, SPAM_DOC)."""
    if kind == "broad core update":
        return [
            "<b>Що радить Google:</b>",
            "• більшості сайтів нічого робити не треба, багато хто апдейту навіть "
            "не помітить;",
            "• якщо позиції просіли - оцінюй через тиждень після завершення, а не "
            "посеред розгортання;",
            "• невелике просідання (з 2-ї на 4-ту позицію) різких змін не потребує; "
            "велике (з 4-ї на 29-ту) - привід оцінити сайт загалом за питаннями "
            "Google про корисний і надійний контент.",
            f"Довідка: {CORE_DOC}",
        ]
    if kind == "spam update":
        return [
            "<b>Перевір сайт на spam-політики Google:</b>",
            "• scaled content abuse - масові сторінки без користі для людей, "
            "незалежно від того, як їх створено;",
            "• куплені посилання без rel=\"sponsored\" або rel=\"nofollow\";",
            "• cloaking - різний контент для Googlebot і для людей;",
            "• expired domain abuse і site reputation abuse (чужий контент на "
            "авторитетному домені заради позицій);",
            "• прихований текст, keyword stuffing, зламані сторінки.",
            "",
            "<b>Якщо просів:</b> усунь порушення. За словами Google, позиції можуть "
            "повернутися, коли системи за кілька місяців побачать, що сайт "
            "відповідає політикам. Після link spam update вагу спамних посилань не "
            "повернути: її просто перестали враховувати.",
            f"Довідка: {SPAM_DOC}",
        ]
    if kind == "reviews update":
        return [
            "<b>Підсиль оглядовий контент:</b>",
            "• досвід із перших рук і докази: фото, виміри, власні дані, скріншоти;",
            "• порівняння з альтернативами, плюси/мінуси, для кого підходить;",
            "• оригінальна оцінка й експертиза автора, а не переказ чужих "
            "специфікацій.",
        ]
    return [
        "<b>Орієнтир:</b> people-first контент - робити для користувача, а не під "
        "пошукову систему; ревізувати сторінки, створені переважно заради трафіку.",
    ]


def _link(incident):
    uri = incident.get("uri", "")
    return f"https://status.search.google.com/{uri}" if uri else \
        "https://status.search.google.com/"


SERVICE_UA = {"crawling": "сканування", "indexing": "індексування",
              "serving": "показ результатів пошуку"}


def build_announce_message(incident):
    """🟡 Google анонсував апдейт, але розгортання ще не почалося."""
    desc = incident.get("external_desc", "Google update")
    kind = update_kind(desc)
    when = scheduled_for(incident)
    e = html.escape
    parts = [
        f"🟡 <b>Анонс: {e(desc)}</b>",
        e(_link(incident)),
        "",
        "Google попередив заздалегідь: розгортання <b>ще не почалося</b>.",
        f"<b>Анонс:</b> {e(start_line(announce_time(incident)))}",
        f"<b>Старт:</b> {e(when) if when else 'дату Google не назвав'}",
        "",
        _intro_line(kind),
        "",
        "<b>Що зробити до старту:</b>",
        "• роботу над сайтом не зупиняй: правки можна вносити й дивитися динаміку;",
        "• записуй дати помітних змін (журнал або анотації в аналітиці) - потім "
        "буде видно, що дав апдейт, а що ваші правки;",
        "• перевір, що трекер позицій знімає важливі запити: буде з чим порівняти "
        "до і після.",
        "",
        "Я напишу ще раз, коли Google почне розгортання.",
    ]
    return "\n".join(parts)


def build_incident_message(incident):
    """⚠️ Збій сервісу Google (Crawling / Indexing / Serving) - не апдейт."""
    desc = incident.get("external_desc", "Google Search incident")
    service = (incident.get("service_name") or "").strip()
    begin = parse_dt(incident.get("begin"))
    end = parse_dt(incident.get("end"))
    e = html.escape
    svc = SERVICE_UA.get(service.lower(), service or "пошук")
    if end:
        parts = [
            f"✅ <b>Збій виправлено: {e(desc)}</b>",
            e(_link(incident)),
            "",
            f"<b>Сервіс:</b> {e(svc)}",
            f"<b>Початок:</b> {e(start_line(begin))}",
            f"<b>Завершення:</b> {e(start_line(end))}",
            f"<b>Тривалість:</b> {e(fmt_duration(begin, end))}",
            "",
            "Перш ніж робити висновки про просідання за ці дні, звір їх із періодом "
            "збою: це проблема на боці Google, а не санкції.",
        ]
    else:
        parts = [
            f"⚠️ <b>Збій у Google: {e(desc)}</b>",
            e(_link(incident)),
            "",
            f"<b>Сервіс:</b> {e(svc)}",
            f"<b>Початок:</b> {e(start_line(begin))}",
            "",
            "Це не апдейт алгоритмів, а технічна проблема на боці Google. "
            "Коливання показів, сканування чи індексації в ці години не означають "
            "санкцій; дані в Search Console можуть з'явитися із затримкою.",
        ]
    return "\n".join(parts)


def build_open_message(incident, history):
    """Повідомлення для інциденту, що ще триває: анонс, старт або збій."""
    if not is_ranking(incident):
        return build_incident_message(incident)
    if phase(incident) == "announced":
        return build_announce_message(incident)
    return build_start_message(incident, history)


def build_start_message(incident, history):
    desc = incident.get("external_desc", "Google update")
    kind = update_kind(desc)
    estimate = rollout_estimate(incident)

    e = html.escape

    parts = [
        f"🔴 <b>Старт: {e(desc)}</b>",
        e(_link(incident)),
        "",
        f"<b>Початок:</b> {e(start_text(incident))}",
    ]
    if was_preannounced(incident):
        parts.append(f"<b>Анонс був:</b> {e(start_line(announce_time(incident)))}")
    parts += [
        f"<b>Розгортання:</b> {e(estimate) if estimate else 'тривалість Google не вказав'}",
        "",
        _intro_line(kind),
        "",
        "<b>Під час розгортання:</b>",
        "• позиції й трафік можуть гойдатися кілька разів, поки апдейт "
        "розкочується, - це нормально;",
        "• звичайну роботу над сайтом не зупиняй: правки можна вносити й дивитися "
        "динаміку;",
        "• записуй дату кожної помітної зміни - потім відрізниш її ефект від "
        "апдейту;",
        "• остаточні висновки - після завершення: окремі дні посеред розгортання "
        "мало що кажуть. Я напишу, коли Google його закінчить.",
        "",
    ]
    parts += _advice_block(kind)

    # Необов'язковий AI-блок (вмикається AI_ANALYSIS=on у .env)
    if AI_ANALYSIS:
        analysis = gpt_analysis(incident, history)
        if analysis:
            parts += ["", "🤖 <b>AI-розбір:</b>", e(analysis)]

    return "\n".join(parts)


def build_end_message(incident):
    if not is_ranking(incident):
        return build_incident_message(incident)
    desc = incident.get("external_desc", "Google update")
    kind = update_kind(desc)
    is_core = kind == "broad core update"
    is_spam = kind == "spam update"
    end = parse_dt(incident.get("end"))
    duration = rollout_duration(incident)

    e = html.escape
    parts = [
        f"🟢 <b>Завершено: {e(desc)}</b>",
        "",
        f"<b>Початок:</b> {e(start_text(incident))}",
        f"<b>Завершення:</b> {e(start_line(end))}",
        f"<b>Тривалість розгортання:</b> {e(duration)}",
        "",
        "<b>Як аналізувати (за порадами Google):</b>",
        "• зачекай щонайменше тиждень після завершення, потім порівняй цей тиждень "
        "у Search Console з тижнем до старту;",
        "• відділяй дрібні коливання (з 2-ї на 4-ту позицію) від реальних "
        "просідань (з 4-ї на 29-ту): перші різких змін не потребують;",
        "• дивись окремо веб-пошук, Картинки, Відео й Новини - просідання може бути "
        "лише в одному з них;",
        "• сегментуй сторінки за типами й шаблонами: шукай патерн, а не окремі "
        "ключі;",
        "• звір динаміку з журналом правок: що ви міняли під час розгортання і що "
        "після цього виросло чи просіло.",
    ]
    if is_core:
        parts += [
            "",
            "<b>Якщо просідання велике:</b>",
            "• оціни сайт загалом, а не лише окремі сторінки, за питаннями Google "
            "про корисний і надійний контент;",
            "• подивись, хто виріс за твоїми запитами і чим їхні сторінки кращі для "
            "користувача;",
            "• без «швидких фіксів» на кшталт «прибрати блок, бо чув, що це погано "
            "для SEO»: переписуй і перебудовуй слабкі сторінки, видалення - "
            "крайній захід;",
            "• ефект від покращень - від кількох днів до кількох місяців, іноді до "
            "наступного core update.",
            f"Довідка: {CORE_DOC}",
        ]
    elif is_spam:
        parts += [
            "",
            "<b>Якщо просів:</b> шукай порушення spam-політик і усувай їх. "
            "Відновлення займає місяці, а вагу спамних посилань після link spam "
            "update не повернути.",
            f"Довідка: {SPAM_DOC}",
        ]
    return "\n".join(parts)


# сколько дней апдейт считается «свежезавершённым» для приветствия новичка
RECENT_END_DAYS = 21


def recent_finished(incidents):
    """Самый недавно завершённый апдейт (если закончился в пределах RECENT_END_DAYS).
    Нужен, чтобы новый подписчик сразу видел контекст, даже если активного нет."""
    best, best_end = None, None
    for inc in incidents:
        if not is_ranking(inc):
            continue
        end = parse_dt(inc.get("end"))
        if not end:
            continue
        if (datetime.now(timezone.utc) - end).days <= RECENT_END_DAYS:
            if best_end is None or end > best_end:
                best, best_end = inc, end
    return best


def build_recent_finished_message(inc):
    desc = inc.get("external_desc", "Google update")
    end = parse_dt(inc.get("end"))
    e = html.escape
    return (
        "ℹ️ Наразі активних апдейтів Google немає.\n\n"
        f"Останній апдейт: <b>{e(desc)}</b>\n"
        f"Завершився: {e(start_line(end))}\n"
        f"Тривалість розгортання: {e(rollout_duration(inc))}\n\n"
        "Я повідомлю, щойно Google запустить наступний."
    )


# ---------------------------------------------------------------------------
# Основная логика
# ---------------------------------------------------------------------------
def fetch_incidents():
    r = requests.get(INCIDENTS_URL, timeout=30,
                     headers={"User-Agent": "google-update-bot/1.0"})
    r.raise_for_status()
    return r.json()


def is_fresh(incident):
    begin = parse_dt(incident.get("begin"))
    if not begin:
        return False
    age_days = (datetime.now(timezone.utc) - begin).days
    return age_days <= LOOKBACK_DAYS


def welcome_text():
    return (
        "✅ Ви підписані на моніторинг апдейтів алгоритмів Google.\n"
        "Повідомлю, коли Google <b>анонсує</b>, <b>запустить</b> або "
        "<b>завершить</b> апдейт (core, spam, reviews тощо) - з коротким розбором "
        "і порадами по аналізу для SEO-спеціаліста. А також про збої сканування, "
        "індексації чи показу результатів.\n\n"
        "💬 <b>Не розумієте якесь SEO-питання?</b> Просто напишіть його сюди - "
        "я відповім на основі офіційної документації Google і дам посилання на "
        "джерело.\n\n"
        "/stop - відписатися."
    )


def _handle_admin(state, cid, cmd, text, incidents):
    """Админ-команды (/check, /announce, /stats). Мутирует переданный state -
    его сохранит вызывающий (run_loop/run_check), без гонки за состояние."""
    if cmd == "/check":
        log.info("Адмін /check від %s", cid)
        try:
            active = _check_incidents(state, fetch_incidents())
            act = active[0]["external_desc"] if active else "немає"
            send_message("✅ Перевірку виконано.\n"
                         f"Активний апдейт: <b>{html.escape(act)}</b>\n"
                         f"Підписників: {len(state.get('subscribers', {}))}",
                         chat_ids=[cid])
        except Exception as e:  # noqa: BLE001
            send_message(f"⚠️ Помилка перевірки: {html.escape(str(e)[:150])}",
                         chat_ids=[cid])

    elif cmd == "/announce":
        payload = text[len("/announce"):].strip()
        if not payload:
            send_message("Використання: /announce &lt;текст для розсилки&gt;",
                         chat_ids=[cid])
            return
        d, dead = send_message(html.escape(payload), chat_ids=get_targets(state))
        _prune_dead(dead, state)
        log.info("Адмін-розсилка від %s -> %d підписникам", cid, d)
        send_message(f"✅ Розіслано {d} підписник(ам).", chat_ids=[cid])

    else:  # /stats або /admin
        active = [i for i in incidents if not i.get("end") and is_fresh(i)]
        send_message(
            "👑 <b>Адмін-панель</b>\n"
            f"Підписників: {len(state.get('subscribers', {}))}\n"
            f"Відстежується інцидентів: {len(state.get('seen', {}))}\n"
            "Активний апдейт: <b>"
            f"{html.escape(active[0]['external_desc']) if active else 'немає'}</b>\n\n"
            "<b>Команди:</b>\n"
            "/check - перевірити Google і розіслати новий апдейт зараз\n"
            "/announce &lt;текст&gt; - розіслати повідомлення всім підписникам\n"
            "/stats - ця панель",
            chat_ids=[cid])


def process_incoming(state, incidents, history, long_poll=0):
    """Обробляє вхідні /start та /stop: керує списком підписників.

    Хто натиснув /start - додається у state['subscribers'] і отримує всі майбутні
    сповіщення + поточні активні апдейти одразу. /stop - відписка.

    long_poll: скільки секунд тримати з'єднання (getUpdates long polling). 0 -
    короткий опит (для --once). У always-on циклі ставимо ~25, щоб реагувати на
    /start майже миттєво, не навантажуючи API.

    Повертає True, якщо були оброблені якісь оновлення; False - оновлень немає;
    None - мережа/Telegram недоступні (сигнал для паузи у run_loop).
    """
    offset = state.get("update_offset", 0)
    try:
        updates = tg_api("getUpdates", offset=offset + 1, timeout=long_poll)
    except Exception as e:  # noqa: BLE001
        log.warning("Не вдалося отримати getUpdates: %s", e)
        return None
    if not updates:
        return False

    subs = state.setdefault("subscribers", {})
    active = [i for i in incidents if not i.get("end") and is_fresh(i)]
    max_id = offset

    for u in updates:
        max_id = max(max_id, u.get("update_id", 0))
        msg = u.get("message") or {}
        chat = msg.get("chat") or {}
        cid = chat.get("id")
        text = (msg.get("text") or "").strip()
        if cid is None or not text:
            continue
        cid = str(cid)
        cmd = text.split()[0].split("@")[0].lower()

        if cmd == "/start":
            subs[cid] = {
                "name": chat.get("title") or chat.get("username")
                or chat.get("first_name") or cid
            }
            log.info("Нова підписка: %s (%s)", cid, subs[cid]["name"])
            try:
                _, dead = send_message(welcome_text(), chat_ids=[cid])
                if active:
                    # йде апдейт - одразу показуємо всі активні
                    for inc in active:
                        send_message(build_open_message(inc, history), chat_ids=[cid])
                else:
                    # активних немає - даємо контекст по останньому завершеному
                    rf = recent_finished(incidents)
                    if rf:
                        send_message(build_recent_finished_message(rf), chat_ids=[cid])
                _prune_dead(dead, state)
            except Exception as e:  # noqa: BLE001
                log.error("Не вдалося привітати підписника %s: %s", cid, e)

        elif cmd == "/stop":
            subs.pop(cid, None)
            log.info("Відписка: %s", cid)
            try:
                send_message("🔕 Ви відписані. /start - щоб підписатися знову.",
                             chat_ids=[cid])
            except Exception:  # noqa: BLE001
                pass

        elif cmd == "/help":
            try:
                send_message(welcome_text(), chat_ids=[cid])
            except Exception:  # noqa: BLE001
                pass

        elif cmd in ("/check", "/announce", "/stats", "/admin") and _is_admin(cid):
            _handle_admin(state, cid, cmd, text, incidents)

        else:
            # будь-який інший текст (або /ask ...) -> питання до бази знань
            question = text[4:].strip() if cmd == "/ask" else text
            answer_question(state, cid, question)

    state["update_offset"] = max_id
    return True


def _rate_ok(state, cid):
    """Проверяет лимиты Q&A (на чат/час + глобально/сутки). Записывает попытку.
    Возвращает True если можно отвечать; иначе шлёт вежливое сообщение и False."""
    now = time.time()
    qa_log = state.setdefault("qa_log", {})
    recent = [t for t in qa_log.get(cid, []) if now - t < 3600]
    if len(recent) >= QA_PER_HOUR:
        qa_log[cid] = recent
        send_message("⏳ Ви досягли ліміту запитань на годину. "
                     "Спробуйте трохи згодом.", chat_ids=[cid])
        return False
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    qd = state.setdefault("qa_today", {"date": today, "count": 0})
    if qd.get("date") != today:
        qd["date"], qd["count"] = today, 0
    if qd["count"] >= QA_PER_DAY:
        send_message("⏳ Денний ліміт запитань вичерпано. Спробуйте завтра.",
                     chat_ids=[cid])
        return False
    recent.append(now)
    qa_log[cid] = recent
    qd["count"] += 1
    return True


def _to_telegram_html(text):
    """Безопасно превращает ответ RAG в Telegram-HTML: код в ```блоках``` -> <pre>,
    `inline` -> <code>, остальное экранируется. Сначала всё экранируем, теги
    добавляем сами - без риска инъекции."""
    out, pos = [], 0
    for m in re.finditer(r"```(?:[a-zA-Z]+)?\n?(.*?)```", text, flags=re.S):
        out.append(_inline(text[pos:m.start()]))
        out.append("<pre>" + html.escape(m.group(1).strip("\n")) + "</pre>")
        pos = m.end()
    out.append(_inline(text[pos:]))
    return "".join(out)


def _inline(seg):
    esc = html.escape(seg)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)  # `x` -> <code>x</code>


def answer_question(state, cid, question):
    """Свободный вопрос -> ответ из базы знаний (RAG) со ссылками на источники."""
    if not question or question.startswith("/") or len(question) < 4:
        return
    if not (kb.available() and OPENAI_API_KEY):
        return  # фича выключена (нет индекса/ключа) - молчим
    if not _rate_ok(state, cid):
        return  # упёрлись в лимит - сообщение уже отправлено
    log.info("Питання від %s: %s", cid, question[:80])
    try:
        tg_api("sendChatAction", chat_id=cid, action="typing")
    except Exception:  # noqa: BLE001
        pass
    try:
        ans, sources = kb.answer(question)
    except Exception as e:  # noqa: BLE001
        log.warning("KB answer помилка: %s", e)
        ans, sources = None, []
    if not ans:
        return
    out = _to_telegram_html(ans)
    if sources:
        out += "\n\n<b>Джерела:</b>\n" + "\n".join(html.escape(u) for u in sources)
    _, dead = send_message(out, chat_ids=[cid])
    _prune_dead(dead, state)


def _check_incidents(state, incidents):
    """Ядро перевірки: розсилає старт/фінал по переходах інцидентів. МУТУЄ state
    (той самий, що збереже викликач - без гонки за станом). Повертає список активних
    апдейтів. Використовується run_check() і адмін-командою /check."""
    seen = state.setdefault("seen", {})
    history = [i for i in incidents if i.get("end")]
    first_run = not state.get("initialized")
    if first_run:
        log.info("Перший запуск - ініціалізую стан без спаму історією")

    for inc in incidents:
        inc_id = inc.get("id")
        if not inc_id:
            continue

        rec = dict(seen.get(inc_id) or {})
        for key in ("notified_announce", "notified_start", "notified_end"):
            rec.setdefault(key, False)
        ph = phase(inc) if is_ranking(inc) else ("ended" if inc.get("end")
                                                  else "rolling_out")
        # Міграція зі старих версій: вони приймали анонс за старт і ставили
        # notified_start. Повертаємо такий запис у стан «анонс надіслано»,
        # щоб справжній старт пізніше теж дійшов до підписників.
        if ph == "announced" and rec["notified_start"] and not rec["notified_end"]:
            rec["notified_start"] = False
            rec["notified_announce"] = True

        # фильтр свежести - только для РЕШЕНИЯ о старте; уже анонсированный, но
        # ещё не закрытый инцидент закрываем всегда (иначе долгий апдейт >LOOKBACK
        # никогда не получит 🟢-сообщение)
        already_open = (rec["notified_start"] or rec["notified_announce"]) \
            and not rec["notified_end"]
        if not is_fresh(inc) and not already_open:
            continue

        has_end = bool(inc.get("end"))

        if first_run:
            # На первом запуске: завершённые помечаем как уже оповещённые молча,
            # а текущие активные - анонсируем (чтобы сразу знать, что идёт апдейт).
            if has_end:
                rec.update(notified_announce=True, notified_start=True,
                           notified_end=True)
            elif _broadcast(build_open_message(inc, history), state):
                if ph == "announced":
                    rec["notified_announce"] = True
                else:
                    rec["notified_start"] = True
            seen[inc_id] = rec
            continue

        # обычный режим
        if ph == "announced":
            if not rec["notified_announce"]:
                if _broadcast(build_announce_message(inc), state):
                    rec["notified_announce"] = True
            seen[inc_id] = rec
            continue

        if not rec["notified_start"]:
            if not is_ranking(inc) and has_end:
                # короткий збій, який уже виправили: одного ✅-повідомлення досить
                rec["notified_start"] = True
            elif _broadcast(build_start_message(inc, history) if is_ranking(inc)
                            else build_incident_message(inc), state):
                rec["notified_start"] = True

        if has_end and rec["notified_start"] and not rec["notified_end"]:
            if _broadcast(build_end_message(inc), state):
                rec["notified_end"] = True

        seen[inc_id] = rec

    state["initialized"] = True
    return [i for i in incidents if not i.get("end") and is_fresh(i)]


def run_check():
    log.info("Перевірка статусу Google...")
    state = load_state()

    try:
        incidents = fetch_incidents()
    except Exception as e:  # noqa: BLE001
        log.error("Не вдалося отримати incidents.json: %s", e)
        # навіть якщо Google недоступний - обробимо підписки і збережемо стан
        try:
            process_incoming(state, [], [])
            save_state(state)
        except Exception:  # noqa: BLE001
            pass
        return

    history = [i for i in incidents if i.get("end")]
    # ВАЖЛИВО: спершу розсилаємо переходи (старт/фінал) наявним підписникам, і лише
    # ПОТІМ обробляємо нові /start (інакше новий підписник отримав би апдейт двічі).
    _check_incidents(state, incidents)
    process_incoming(state, incidents, history)

    save_state(state)
    log.info("Перевірка завершена. Інцидентів: %d, підписників: %d",
             len(state.get("seen", {})), len(state.get("subscribers", {})))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_send(args):
    """Ручна розсилка довільного тексту всім підписникам (/start).

    python bot.py --send "Текст повідомлення"
    python bot.py --send            # спитає текст інтерактивно (багаторядково)
    """
    idx = args.index("--send")
    rest = [a for a in args[idx + 1:] if not a.startswith("--")]
    text = " ".join(rest).strip()
    if not text:
        print("Введи текст повідомлення (підтримує HTML <b>/<a>). "
              "Завершення: порожній рядок + Enter або Ctrl+Z/Ctrl+D:")
        lines = []
        try:
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
        except EOFError:
            pass
        text = "\n".join(lines).strip()
    if not text:
        print("Порожнє повідомлення - нічого не відправлено.")
        return
    targets = get_targets(load_state())  # лише підписники
    send_message(text, chat_ids=targets)
    print(f"Готово: відправлено {len(targets)} підписник(ам).")


def main():
    args = sys.argv[1:]
    if "--send" in args:
        cmd_send(args)
        return
    if "--test" in args:
        targets = get_targets(load_state())
        send_message("✅ Тестове повідомлення від SEO-бота. Зв'язок працює.",
                     chat_ids=targets)
        print(f"Тест надіслано {len(targets)} підписник(ам).")
        return
    if "--once" in args:
        run_check()
        return

    run_loop()


def run_loop():
    """Always-on режим. Один процес робить ДВА діла одночасно:
      1) РЕАЛЬНИЙ ЧАС: відповіді на питання (RAG) і /start - через long-poll
         getUpdates (~25 с, фактично миттєво), у кожній ітерації циклу;
      2) СПОВІЩЕННЯ: перевірка статусу Google раз на POLL_MINUTES і розсилка
         стартів/фіналів апдейтів підписникам.

    Два блоки захищені незалежно: збій перевірки Google НЕ підвішує відповіді на
    питання, і навпаки. Тому бот «завжди відповідає в реальному часі»."""
    log.info("🤖 Бот запущено (always-on). Питання/RAG - у реальному часі; "
             "сповіщення про апдейти Google - кожні %g хв. KB: %s.",
             POLL_MINUTES, "увімкнено" if kb.available() else "вимкнено (немає індексу)")
    google_interval = POLL_MINUTES * 60
    last_google = 0.0
    incidents, history = [], []
    err_streak = 0  # скільки getUpdates поспіль впало - для наростаючої паузи

    while True:
        # --- блок 1: рідкісна перевірка Google (+ розсилка апдейтів) ---
        if time.time() - last_google >= google_interval:
            last_google = time.time()  # ставимо одразу, щоб збій не зациклив
            try:
                run_check()
                incidents = fetch_incidents()
                history = [i for i in incidents if i.get("end")]
            except Exception as e:  # noqa: BLE001
                log.warning("Перевірка Google не вдалася (повтор за %g хв.): %s",
                            POLL_MINUTES, e)

        # --- блок 2: реальний час - питання та /start (long-poll до ~25с) ---
        try:
            state = load_state()
            res = process_incoming(state, incidents, history, long_poll=25)
            if res:
                save_state(state)
            if res is None:
                # Мережа/Telegram лежать: помилка (напр. 502) повертається
                # миттєво, без паузи цикл молотить кілька запитів на секунду
                # і роздуває лог (інциденти 08.07 та 14.07.2026).
                err_streak = min(err_streak + 1, 6)
                time.sleep(10 * err_streak)  # 10..60 с
            else:
                err_streak = 0
        except Exception as e:  # noqa: BLE001
            log.warning("Обробка вхідних не вдалася: %s", e)
            time.sleep(5)  # коротка пауза, щоб не крутити помилку у щільному циклі


if __name__ == "__main__":
    main()
