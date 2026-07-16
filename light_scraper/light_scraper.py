#!/usr/bin/env python3
"""
اسکریپر سبک: جستجوی گوگل درباره «انتقال پایتخت از تهران» و موضوعات مشابه،
استخراج متن صفحات و ذخیره دیدگاه‌های مرتبط با جغرافیا/جغرافیدانان در اکسل.

اجرا:
    pip install -r requirements.txt
    python light_scraper.py --queries queries.txt --results 8 --output output.xlsx

توجه: گوگل اسکرپ مستقیم HTML نتایج جستجو را دوست ندارد و ممکن است بعد از چند
اجرای پیاپی، IP شما را موقتاً بلاک کند یا کپچا نشان دهد. برای کاهش این ریسک:
  - بین درخواست‌ها تاخیر تصادفی گذاشته شده.
  - تعداد نتایج در هر عبارت جستجو را کم نگه دارید (پیش‌فرض ۸).
  - اگر بلاک شدید، چند دقیقه صبر کنید یا VPN/IP را عوض کنید.
"""

import argparse
import random
import re
import time
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from googlesearch import search

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

# کلمات کلیدی که نشان‌دهنده ارتباط متن با جغرافیا/جغرافیدانان است
GEOGRAPHY_KEYWORDS = [
    "جغرافیدان", "جغرافی‌دان", "جغرافیا", "جغرافیایی",
    "آمایش سرزمین", "برنامه‌ریزی شهری", "جغرافیای سیاسی", "ژئوپلیتیک",
    "استاد جغرافیا", "دکترای جغرافیا", "گروه جغرافیا",
]

# کلماتی که نشان می‌دهند جمله احتمالاً بیان یک «دیدگاه/نظر» است
OPINION_HINTS = [
    "معتقد است", "بر این باور است", "به نظر", "پیشنهاد می", "می‌گوید",
    "اظهار داشت", "تاکید کرد", "هشدار داد", "دیدگاه", "نظر", "می‌نویسد",
]

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟])\s+")


def load_queries(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def google_urls(query: str, num_results: int) -> list[str]:
    try:
        return list(search(query, num_results=num_results, lang="fa"))
    except Exception as exc:
        print(f"  [!] جستجوی گوگل برای «{query}» شکست خورد: {exc}")
        return []


def fetch_text(url: str) -> tuple[str, str] | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except Exception as exc:
        print(f"  [!] دریافت {url} شکست خورد: {exc}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else ""
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    body_text = "\n".join(p for p in paragraphs if len(p) > 30)
    return title, body_text


def geography_snippets(text: str) -> list[str]:
    sentences = SENTENCE_SPLIT_RE.split(text)
    snippets = []
    for sentence in sentences:
        if any(kw in sentence for kw in GEOGRAPHY_KEYWORDS):
            snippets.append(sentence.strip()[:400])
    return snippets[:5]


def has_opinion_language(text: str) -> bool:
    return any(hint in text for hint in OPINION_HINTS)


def scrape(queries: list[str], results_per_query: int, delay_range: tuple[float, float]):
    rows = []
    seen_urls = set()

    for query in queries:
        print(f"[*] جستجوی: {query}")
        urls = google_urls(query, results_per_query)
        time.sleep(random.uniform(*delay_range))

        for url in urls:
            if url in seen_urls:
                continue
            seen_urls.add(url)

            print(f"    -> {url}")
            fetched = fetch_text(url)
            time.sleep(random.uniform(*delay_range))
            if not fetched:
                continue

            title, body_text = fetched
            if not body_text:
                continue

            snippets = geography_snippets(body_text)
            rows.append({
                "query": query,
                "url": url,
                "domain": urlparse(url).netloc,
                "title": title,
                "geography_related": bool(snippets),
                "geography_keyword_hits": sum(
                    body_text.count(kw) for kw in GEOGRAPHY_KEYWORDS
                ),
                "has_opinion_language": has_opinion_language(body_text),
                "geography_snippets": " | ".join(snippets),
                "text_length": len(body_text),
                "scraped_at": datetime.now().isoformat(timespec="seconds"),
            })

    return rows


def save_excel(rows: list[dict], output_path: str):
    df = pd.DataFrame(rows)
    if df.empty:
        print("[!] هیچ داده‌ای برای ذخیره وجود ندارد.")
        return

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="همه نتایج", index=False)
        df[df["geography_related"]].to_excel(
            writer, sheet_name="فقط مرتبط با جغرافیا", index=False
        )

        summary = pd.DataFrame([
            {"معیار": "تعداد کل صفحات بررسی‌شده", "مقدار": len(df)},
            {"معیار": "تعداد صفحات مرتبط با جغرافیا", "مقدار": int(df["geography_related"].sum())},
            {
                "معیار": "درصد صفحات مرتبط با جغرافیا",
                "مقدار": round(100 * df["geography_related"].mean(), 1),
            },
        ])
        summary.to_excel(writer, sheet_name="خلاصه", index=False)

    print(f"[+] ذخیره شد: {output_path} ({len(df)} ردیف)")


def main():
    parser = argparse.ArgumentParser(description="اسکریپر سبک انتقال پایتخت")
    parser.add_argument("--queries", default="queries.txt", help="فایل عبارت‌های جستجو")
    parser.add_argument("--results", type=int, default=8, help="تعداد نتایج هر عبارت")
    parser.add_argument("--output", default="output.xlsx", help="فایل خروجی اکسل")
    parser.add_argument(
        "--delay", nargs=2, type=float, default=(2.0, 5.0),
        metavar=("MIN", "MAX"), help="بازه تاخیر بین درخواست‌ها (ثانیه)"
    )
    args = parser.parse_args()

    queries = load_queries(args.queries)
    rows = scrape(queries, args.results, tuple(args.delay))
    save_excel(rows, args.output)


if __name__ == "__main__":
    main()
