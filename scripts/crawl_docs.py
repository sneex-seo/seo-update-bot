# -*- coding: utf-8 -*-
"""ОФЛАЙН (раз): качает тексты страниц developers.google из data/seo_sources.json
и кладёт в data/docs_pages.jsonl как {url, title, text}.

Запуск:  python scripts/crawl_docs.py
"""
import os
import sys
import json
import time

import requests
from bs4 import BeautifulSoup

sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "data", "seo_sources.json")
OUT = os.path.join(BASE, "data", "docs_pages.jsonl")

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; seo-kb-crawler/1.0)"}
SELECTORS = [".devsite-article-body", "main", "article"]


def extract_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    node = None
    for sel in SELECTORS:
        node = soup.select_one(sel)
        if node:
            break
    node = node or soup.body or soup
    title = (soup.title.get_text(strip=True) if soup.title else "")
    text = node.get_text("\n", strip=True)
    # схлопываем пустые строки
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return title, "\n".join(lines)


def main():
    sources = json.load(open(SRC, encoding="utf-8"))
    urls = []
    seen = set()
    for s in sources:
        u = s.get("url")
        if u and u not in seen:
            seen.add(u)
            urls.append(u)
    print(f"Сторінок до завантаження: {len(urls)}")

    sess = requests.Session()
    sess.headers.update(HEADERS)
    ok = fail = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for i, url in enumerate(urls, 1):
            try:
                r = sess.get(url, timeout=30)
                r.raise_for_status()
                title, text = extract_text(r.text)
                if len(text) < 200:
                    print(f"  [{i}/{len(urls)}] мало тексту, пропуск: {url}")
                    fail += 1
                    continue
                f.write(json.dumps({"url": url, "title": title, "text": text},
                                   ensure_ascii=False) + "\n")
                ok += 1
                if i % 20 == 0:
                    print(f"  [{i}/{len(urls)}] ok={ok} fail={fail}")
            except Exception as e:  # noqa: BLE001
                fail += 1
                print(f"  [{i}/{len(urls)}] ПОМИЛКА {url}: {e}")
            time.sleep(0.3)
    print(f"Готово. Збережено сторінок: {ok}, помилок/пропусків: {fail} -> {OUT}")


if __name__ == "__main__":
    main()
