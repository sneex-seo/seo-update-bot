"""Тести логіки бота на прикладах у форматі incidents.json статус-сторінки Google."""
import re

import pytest

import bot


def upd(when, text):
    return {"when": when, "created": when, "modified": when,
            "status": "SERVICE_INFORMATION", "text": text}


def incident(iid, desc, begin, updates, end=None, service="Ranking"):
    return {"id": iid, "external_desc": desc, "begin": begin, "end": end,
            "service_name": service, "uri": f"incidents/{iid}", "updates": updates}


ANNOUNCED = incident(
    "core-dec", "December 2030 core update", "2030-11-24T15:02:00+00:00",
    [upd("2030-11-24T15:03:11+00:00",
         "Preannounced the December 2030 core update. This update is scheduled "
         "to be released in December 2030.")])

RELEASED_AFTER_ANNOUNCE = dict(ANNOUNCED, updates=ANNOUNCED["updates"] + [
    upd("2030-12-10T16:00:00+00:00",
        "Released the December 2030 core update. The rollout may take up to "
        "3 weeks to complete.")])

SPAM = incident(
    "spam-dec", "December 2030 spam update", "2030-12-08T08:29:00+00:00",
    [upd("2030-12-08T08:29:34+00:00",
         "Released the December 2030 spam update, which applies globally. "
         "The rollout may take up to a week to complete.")])

CORE_DONE = incident(
    "core-nov", "November 2030 core update", "2030-11-10T18:06:00+00:00",
    [upd("2030-11-10T18:07:10+00:00",
         "Released the November 2030 core update. The rollout may take up to "
         "2 weeks to complete."),
     upd("2030-11-24T14:03:26+00:00", "The rollout was complete as of November 24, 2030.")],
    end="2030-11-24T14:03:00+00:00")

# Google опублікував запис про старт заднім числом (як December 2026 core update:
# розгортання з 2 грудня, запис «Released ... on December 2» - 16 грудня).
BACKDATED = dict(ANNOUNCED, updates=ANNOUNCED["updates"] + [
    upd("2030-12-16T16:35:47+00:00",
        "Released the December 2030 core update on December 2, 2030. This core "
        "update applies to all locations and languages. The rollout may take up "
        "to 3 weeks to complete.")])
BACKDATED_DONE = dict(BACKDATED, end="2030-12-18T10:10:00+00:00", updates=BACKDATED["updates"] + [
    upd("2030-12-18T10:09:53+00:00", "The rollout was complete as of December 18, 2030.")])

SERVING = incident(
    "srv", "Serving was experiencing an issue", "2030-02-25T03:55:00+00:00",
    [upd("2030-02-25T04:00:00+00:00", "Serving was experiencing an issue."),
     upd("2030-02-25T04:12:00+00:00", "We fixed the issue with serving.")],
    end="2030-02-25T04:10:00+00:00", service="Serving")


def text(msg):
    return re.sub(r"<[^>]+>", "", msg)


# --- фаза і час старту ------------------------------------------------------

def test_phase():
    assert bot.phase(ANNOUNCED) == "announced"
    assert bot.phase(RELEASED_AFTER_ANNOUNCE) == "rolling_out"
    assert bot.phase(SPAM) == "rolling_out"
    assert bot.phase(CORE_DONE) == "ended"


def test_scheduled_text_with_released_word_is_not_a_start():
    # «scheduled to be released» містить слово released, але це ще анонс
    assert bot.release_update(ANNOUNCED) is None


def test_rollout_start_after_announce_is_release_time():
    assert bot.rollout_start(RELEASED_AFTER_ANNOUNCE).isoformat().startswith("2030-12-10T16:00")
    # без анонсу - begin інциденту, як на статус-сторінці
    assert bot.rollout_start(CORE_DONE).isoformat().startswith("2030-11-10T18:06")


def test_backdated_release_uses_date_from_text():
    assert bot.stated_release_date(BACKDATED).isoformat() == "2030-12-02"
    assert bot.rollout_start(BACKDATED).isoformat().startswith("2030-12-02T08:00")
    assert bot.release_reported_late(BACKDATED).isoformat() == "2030-12-16"
    # без дати в тексті - як і раніше, час запису «Released»
    assert bot.stated_release_date(RELEASED_AFTER_ANNOUNCE) is None
    assert bot.release_reported_late(RELEASED_AFTER_ANNOUNCE) is None


def test_backdated_release_messages():
    msg = text(bot.build_start_message(BACKDATED, []))
    assert "Початок: 2 грудня 2030 року (Google повідомив лише 16 грудня)" in msg
    assert "Розгортання: до 3 тижнів" in msg
    msg = text(bot.build_end_message(BACKDATED_DONE))
    assert "Початок: 2 грудня 2030 року (Google повідомив лише 16 грудня)" in msg
    assert "Тривалість розгортання: 16 дн." in msg
    assert "Тривалість розгортання: 16 дн." in text(bot.build_recent_finished_message(BACKDATED_DONE))


def test_same_day_stated_date_has_no_note():
    spam = dict(SPAM, updates=[upd("2030-12-08T16:29:34+00:00",
                "Released the December 2030 spam update on December 8, 2030.")])
    msg = text(bot.build_start_message(spam, []))
    assert "Початок: 8 грудня 2030 року\n" in msg and "повідомив лише" not in msg


@pytest.mark.parametrize("phrase, expected", [
    ("The rollout may take up to 2 weeks to complete.", "до 2 тижнів"),
    ("The rollout may take up to two weeks to complete.", "до 2 тижнів"),
    ("The rollout may take up to a week to complete.", "до тижня"),
    ("The rollout may take a few days to complete.", "кілька днів"),
    ("The rollout may take up to 3 weeks to complete.", "до 3 тижнів"),
    ("The rollout will take about a month.", "близько місяця"),
    ("The rollout will take 2 weeks.", "2 тижні"),
    ("No estimate here.", None),
])
def test_rollout_estimate(phrase, expected):
    inc = incident("x", "X update", "2030-01-01T00:00:00+00:00",
                   [upd("2030-01-01T00:00:00+00:00", phrase)])
    assert bot.rollout_estimate(inc) == expected


def test_scheduled_for():
    assert bot.scheduled_for(ANNOUNCED) == "у грудні 2030 року"
    assert bot.scheduled_for(SPAM) is None


# --- тексти повідомлень -----------------------------------------------------

def test_announce_message():
    msg = text(bot.build_open_message(ANNOUNCED, []))
    assert msg.startswith("🟡 Анонс: December 2030 core update")
    assert "ще не почалося" in msg and "у грудні 2030 року" in msg
    assert "Розгортання: до 2 тижнів" not in msg


def test_start_message_uses_google_estimate():
    msg = text(bot.build_start_message(SPAM, []))
    assert msg.startswith("🔴 Старт: December 2030 spam update")
    assert "Розгортання: до тижня" in msg
    msg = text(bot.build_start_message(RELEASED_AFTER_ANNOUNCE, []))
    assert "Розгортання: до 3 тижнів" in msg and "Анонс був:" in msg
    assert "10 грудня 2030 року" in msg


def test_end_message_duration_from_release():
    done = dict(RELEASED_AFTER_ANNOUNCE, end="2030-12-24T16:00:00+00:00")
    msg = text(bot.build_end_message(done))
    assert "Тривалість розгортання: 14 дн." in msg


def test_serving_issue_is_not_an_update():
    msg = text(bot.build_end_message(SERVING))
    assert msg.startswith("✅ Збій виправлено")
    assert "показ результатів пошуку" in msg and "Тривалість: 15 хв." in msg
    assert "core" not in msg.lower()


# --- розсилка за переходами -------------------------------------------------

@pytest.fixture
def sent(monkeypatch):
    out = []

    def fake_send(msg, chat_ids=None):
        out.append(text(msg))
        return len(chat_ids or []), []

    monkeypatch.setattr(bot, "send_message", fake_send)
    return out


def state_with_sub(seen=None):
    return {"seen": seen or {}, "initialized": True,
            "subscribers": {"1": {"name": "test"}}, "update_offset": 0}


def test_announce_then_release_then_end(sent):
    state = state_with_sub()
    bot._check_incidents(state, [ANNOUNCED])
    bot._check_incidents(state, [ANNOUNCED])  # повтор без змін - тиша
    bot._check_incidents(state, [RELEASED_AFTER_ANNOUNCE])
    done = dict(RELEASED_AFTER_ANNOUNCE, end="2030-12-24T16:00:00+00:00")
    bot._check_incidents(state, [done])
    assert [m.split(":")[0] for m in sent] == ["🟡 Анонс", "🔴 Старт", "🟢 Завершено"]


def test_migration_from_old_state(sent):
    # стара версія вже надіслала «Старт» на анонс і поставила notified_start
    state = state_with_sub({"core-dec": {"notified_start": True, "notified_end": False}})
    bot._check_incidents(state, [ANNOUNCED])
    assert sent == []
    rec = state["seen"]["core-dec"]
    assert rec["notified_announce"] and not rec["notified_start"]
    bot._check_incidents(state, [RELEASED_AFTER_ANNOUNCE])
    assert len(sent) == 1 and sent[0].startswith("🔴 Старт")


def test_short_serving_issue_sends_one_message(sent):
    state = state_with_sub()
    bot._check_incidents(state, [SERVING])
    assert len(sent) == 1 and sent[0].startswith("✅ Збій виправлено")


def test_first_run_is_silent_for_history(sent):
    state = state_with_sub()
    state["initialized"] = False
    bot._check_incidents(state, [CORE_DONE, ANNOUNCED])
    assert len(sent) == 1 and sent[0].startswith("🟡 Анонс")


@pytest.mark.parametrize("env, minutes", [
    ({}, 30.0),
    ({"POLL_MINUTES": "15"}, 15.0),
    ({"POLL_HOURS": "4"}, 240.0),
    ({"POLL_MINUTES": "30", "POLL_HOURS": "4"}, 30.0),
    ({"POLL_MINUTES": "1"}, 5.0),
])
def test_poll_minutes(monkeypatch, env, minutes):
    monkeypatch.delenv("POLL_MINUTES", raising=False)
    monkeypatch.delenv("POLL_HOURS", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert bot._poll_minutes() == minutes
