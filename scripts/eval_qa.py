# -*- coding: utf-8 -*-
"""Нагрузочный тест качества RAG-Q&A: гоняет набор вопросов через kb.answer,
оценивает каждый ответ GPT-судьёй (gpt-4o-mini), пишет отчёт.

Запуск: python scripts/eval_qa.py [путь_к_отчёту.md]
"""
import os
import sys
import json
import re
from concurrent.futures import ThreadPoolExecutor

import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.stdout.reconfigure(encoding="utf-8")
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE, ".env"))
except ImportError:
    pass

import kb  # noqa: E402

KEY = os.getenv("OPENAI_API_KEY", "").strip()
JUDGE_MODEL = "gpt-4o-mini"

QUESTIONS = [
    # --- індексація / сканування ---
    "Чим відрізняється robots.txt від noindex і коли що використовувати?",
    "Як прибрати сторінку з індексу Google?",
    "Чи можна закрити сторінку від індексації через robots.txt?",
    "Як керувати краулінговим бюджетом на великому сайті?",
    "Як Googlebot рендерить JavaScript і чи бачить він контент, доданий JS?",
    "Як закрити від індексації GET-параметри і сторінки фільтрів у каталозі?",
    "Чи потрібно індексувати сторінки сортування товарів?",
    "Що таке soft 404 і як його виправити?",
    "Як знайти і виправити сторінки-сироти (orphan pages)?",
    "Чи варто закривати сторінки пагінації від індексації?",
    "як закрыть от индексации страницы с utm-метками",
    "Як працює тег noindex і куди його ставити?",
    # --- canonical / дублі ---
    "Що таке canonical і навіщо він потрібен?",
    "Який canonical ставити на сторінках пагінації?",
    "Чи можна використовувати міждоменний canonical?",
    "canonical чи 301 редирект — коли що обрати?",
    "Чи є штраф за дубльований контент?",
    "Як правильно налаштувати канонічну версію www чи без www?",
    "Як уникнути дублів через http і https?",
    "Дублі сторінок через параметри URL — як вирішити?",
    # --- sitemap ---
    "Скільки URL можна додати в один файл sitemap?",
    "Що таке sitemap index і коли він потрібен?",
    "Чи треба додавати зображення і відео в sitemap?",
    "Як часто оновлювати sitemap і чи важливий lastmod?",
    # --- багатомовність / міжнародне ---
    "Інтернет-магазин українською та російською — оптимізувати кожну версію окремо чи робити переклад слово в слово?",
    "Як правильно налаштувати hreflang для двомовного сайту?",
    "Навіщо потрібен x-default у hreflang?",
    "ccTLD, піддомен чи підпапка — що краще для міжнародного SEO?",
    "Як налаштувати геотаргетинг для різних країн?",
    "якие ошибки hreflang самые частые и как их избежать",
    # --- редиректи ---
    "Чим відрізняється 301 від 302 редиректу?",
    "Чи шкідливі ланцюжки редиректів?",
    "Як правильно зробити переїзд сайту на новий домен?",
    "Чи передає вагу JavaScript-редирект?",
    "Що краще для SEO: 301 редирект чи meta refresh?",
    # --- структуровані дані ---
    "Які типи структурованих даних підтримує Google?",
    "Як розмітити товар через структуровані дані Product?",
    "Як додати розмітку breadcrumbs?",
    "Чим тестувати структуровані дані?",
    "Чи дають відгуки (review) розширені сніпети і за яких умов?",
    # --- page experience / CWV ---
    "Що таке Core Web Vitals і які метрики туди входять?",
    "Що таке mobile-first indexing?",
    "Чи потрібен AMP у 2026 році?",
    "Чи впливає швидкість завантаження на ранжування?",
    "Що таке LCP і як його покращити?",
    # --- контент / якість ---
    "Як Google ставиться до контенту, згенерованого AI?",
    "Що таке тонкий контент (thin content) і чим він небезпечний?",
    "Що таке E-E-A-T і як його посилити?",
    "Що таке doorway-сторінки?",
    "як писать helpful content по гайдлайнам гугла",
    # --- посилання ---
    "Чим відрізняються nofollow, sponsored і ugc?",
    "Як правильно робити внутрішню перелінковку?",
    "Що таке disavow і коли його застосовувати?",
    "Що вважається посилальним спамом?",
    # --- мета / вигляд у видачі ---
    "Які найкращі практики для title?",
    "Яка оптимальна довжина meta description?",
    "Чому Google переписує мій title у видачі?",
    "Як впливає favicon на видачу?",
    "Як отримати сайтлінки (sitelinks)?",
    # --- технічне ---
    "Чим відрізняється 404 від 410?",
    "Чи актуальні теги rel=next/prev для пагінації?",
    "Як SEO-оптимізувати нескінченне прокручування (infinite scroll)?",
    "Як правильно обробляти фасетну навігацію в каталозі?",
    "Як оптимізувати сторінки пагінації для SEO?",
    "Як перенести сайт на https без втрат у пошуку?",
    # --- мобільне ---
    "Що таке mobile-first indexing і як до нього підготуватися?",
    "Чи потрібен окремий мобільний піддомен m.?",
    # --- апдейти / відновлення ---
    "Скільки триває broad core update?",
    "Як відновитися після падіння через core update?",
    "Що перевірити після спам-апдейту Google?",
    # --- різне / каверзне ---
    "Чи можна показувати Google і користувачу різний контент?",
    "Як правильно закрити кошик і сторінку оформлення замовлення від індексації?",
    "Чи впливають поведінкові фактори на ранжування в Google?",
    "Що робити з застарілими сторінками акцій, яких вже немає?",
    "Як правильно працювати з 404-сторінками на сайті?",
    "Чи потрібен файл llms.txt і чи враховує його Google?",  # навмисно поза базою
]


def detect_no_answer(text):
    if not text:
        return True
    t = text.lower()
    markers = ["немає відповіді", "не містить", "відсутня інформація",
               "немає інформації", "не знайдено", "база не містить",
               "немає прямої відповіді", "у наданому контексті немає"]
    return any(m in t for m in markers)


def judge(q, answer, sources):
    prompt = (
        "Ти — головний SEO-експерт-рецензент. Оціни відповідь бота 1-5 за ФАКТИЧНОЮ "
        "коректністю згідно з ОФІЦІЙНОЮ позицією Google.\n"
        "ВАЖЛИВІ правила оцінювання:\n"
        "- Якщо Google офіційно НЕ підтверджує якийсь фактор (напр. поведінкові "
        "метрики як прямий сигнал ранжування), то чесна відповідь у дусі 'Google "
        "цього офіційно не підтверджує / немає чіткої позиції' є ПРАВИЛЬНОЮ "
        "(score 4-5), а не помилкою.\n"
        "- Якщо питання поза сферою Google (напр. файл llms.txt), чесне 'це поза "
        "офіційними рекомендаціями Google' — теж ПРАВИЛЬНО (4-5).\n"
        "- Карай (1-2) лише за фактично НЕВІРНУ або оманливу інформацію.\n"
        "verdict: ok (вірно й корисно), weak (частково), wrong (фактично невірно), "
        "gap (бот не зміг відповісти, хоча мав би, і тема реально в межах Google).\n"
        "Поверни СУВОРО JSON: {\"score\": <1-5>, \"verdict\": \"ok|weak|wrong|gap\", "
        "\"note\": \"<коротко укр>\"}.\n\n"
        f"Питання: {q}\n\nВідповідь бота: {answer}\n\nДжерела: {sources}"
    )
    try:
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
            json={"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0, "response_format": {"type": "json_object"}},
            timeout=60,
        )
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
    except Exception as e:  # noqa: BLE001
        return {"score": 0, "verdict": "error", "note": str(e)[:80]}


def run_one(i, q):
    try:
        ans, src = kb.answer(q)
        j = judge(q, ans or "", src)
        return {"i": i, "q": q, "answer": ans or "", "sources": src,
                "no_answer": detect_no_answer(ans), **j}
    except Exception as e:  # noqa: BLE001 — один битый вопрос не валит весь прогон
        return {"i": i, "q": q, "answer": "", "sources": [], "score": 0,
                "verdict": "error", "note": str(e)[:80], "no_answer": True}


def main():
    kb._load()  # прогрев индекса до тредов
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "eval_report.md")
    questions = QUESTIONS
    if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
        questions = [s for ln in open(sys.argv[2], encoding="utf-8")
                     if (s := ln.strip()) and not s.startswith("#")]
    print(f"Вопросов: {len(questions)}. Гоню...")
    results = [None] * len(questions)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_one, i, q): i for i, q in enumerate(questions)}
        done = 0
        for fut in list(futs):
            r = fut.result()
            results[r["i"]] = r
            done += 1
            print(f"  [{done}/{len(questions)}] score={r.get('score')} {r['verdict']:5} | {r['q'][:50]}")

    scores = [r["score"] for r in results if r["score"]]
    by_verdict = {}
    for r in results:
        by_verdict[r["verdict"]] = by_verdict.get(r["verdict"], 0) + 1
    avg = sum(scores) / len(scores) if scores else 0

    lines = ["# Звіт тестування RAG-Q&A бота\n",
             f"Питань: {len(questions)} | Середній бал: **{avg:.2f}/5**\n",
             f"Розподіл вердиктів: {by_verdict}\n",
             "\n## Слабкі / проблемні (score<=3 або wrong/error)\n"]
    weak = [r for r in results if r["score"] <= 3 or r["verdict"] in ("wrong", "error")]
    if not weak:
        lines.append("Немає — усі відповіді 4-5.\n")
    for r in sorted(weak, key=lambda x: x["score"]):
        lines.append(f"- **[{r['score']} {r['verdict']}]** {r['q']}\n  - _{r.get('note','')}_\n")

    lines.append("\n## Усі відповіді\n")
    for r in results:
        lines.append(f"\n### {r['i']+1}. {r['q']}\n")
        lines.append(f"**Бал:** {r['score']}/5 ({r['verdict']}) — {r.get('note','')}\n\n")
        lines.append(f"{r['answer']}\n\n")
        lines.append("Джерела: " + (", ".join(r["sources"]) or "—") + "\n")

    open(out_path, "w", encoding="utf-8").write("\n".join(lines))
    print(f"\nСередній бал: {avg:.2f}/5 | вердикти: {by_verdict}")
    print(f"Звіт: {out_path}")


if __name__ == "__main__":
    main()
