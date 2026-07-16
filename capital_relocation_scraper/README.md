# سامانه پژوهشی تحلیل دیدگاه‌های انتقال پایتخت ایران

این پروژه یک سامانه پژوهشی پایتون است که مطالب منتشرشده در وب درباره «انتقال پایتخت
ایران» را پیدا می‌کند، متن مقالات را استخراج می‌کند، افرادی را که درباره این موضوع
اظهارنظر کرده‌اند شناسایی می‌کند، دیدگاه هر فرد را طبقه‌بندی می‌کند و نتیجه نهایی را
در یک فایل Excel چندشیتی (`iran_capital_relocation_viewpoints.xlsx`) ذخیره می‌کند.

## چرا HTML نتایج Google مستقیماً اسکرپ نمی‌شود؟

اسکرپ مستقیم صفحه نتایج جستجوی گوگل می‌تواند به مسدودشدن IP، نمایش CAPTCHA و نقض
شرایط استفاده گوگل منجر شود. به همین دلیل این پروژه هرگز HTML صفحه نتایج را پارس
نمی‌کند. به‌جای آن یکی از روش‌های زیر (قابل انتخاب از `config.yaml`) استفاده می‌شود:

| موتور (`search.engine`) | توضیح | نیازمند کلید API |
|---|---|---|
| `google_cse` (پیشنهاد اصلی) | Google Programmable Search / Custom Search JSON API | بله |
| `serpapi` | سرویس واسط SerpAPI | بله |
| `bing` | Bing Web Search API | بله |
| `url_list` | خواندن فهرست URL از فایل CSV/Excel دستی | خیر |

## معماری پروژه

```text
capital_relocation_scraper/
├── main.py                  # نقطه ورود و CLI
├── config.py                 # بارگذاری تنظیمات (YAML + .env) با Pydantic Settings
├── config.yaml                # تنظیمات غیرمحرمانه
├── queries.txt                 # عبارت‌های جستجو
├── models.py                    # مدل‌های داده مشترک (SearchResult, ArticleContent, PersonMention, Statement)
├── .env.example
├── requirements.txt
│
├── search/                # جستجو و دریافت فهرست URL
│   ├── search_engine.py       # رابط انتزاعی + factory انتخاب موتور
│   ├── google_cse.py
│   ├── serpapi_search.py
│   ├── bing_search.py
│   └── url_loader.py
│
├── scraper/                # دریافت و استخراج متن صفحات
│   ├── page_fetcher.py         # httpx + robots.txt + retry + Playwright اختیاری
│   ├── article_extractor.py     # trafilatura → readability → newspaper3k → bs4
│   └── text_cleaner.py
│
├── extraction/              # شناسایی اشخاص، تخصص، دیدگاه، دلایل، مکان
│   ├── lexicons.py               # واژه‌نامه‌ها و الگوهای مرجع
│   ├── person_extractor.py
│   ├── expertise_extractor.py
│   ├── quote_extractor.py
│   ├── viewpoint_extractor.py
│   ├── reason_extractor.py
│   ├── location_extractor.py
│   ├── pipeline.py                # ترکیب همه ماژول‌های بالا
│   └── llm_extractor.py            # نسخه پیشرفته اختیاری با مدل زبانی
│
├── processing/              # نرمال‌سازی، حذف تکرار، اعتبارسنجی
│   ├── normalizer.py
│   ├── deduplicator.py
│   └── validator.py
│
├── output/                  # خروجی Excel
│   ├── excel_exporter.py
│   └── reports.py
│
├── utils/                   # لاگ، retry، تاریخ شمسی، checkpoint، سریالایز
├── data/{raw,processed,checkpoints}/
├── logs/
└── tests/                    # تست‌های واحد + متن‌های نمونه فارسی
```

## نصب

```bash
python3 -m venv .venv
# ویندوز: .venv\Scripts\activate | لینوکس/مک: source .venv/bin/activate
pip install -r requirements.txt
```

اگر می‌خواهید از رندر صفحات JavaScript-محور با Playwright استفاده کنید:

```bash
playwright install chromium
```

## تنظیم کلیدهای API

فایل `.env.example` را کپی کرده و به `.env` تغییر نام دهید، سپس کلیدهای لازم را پر کنید:

```bash
cp .env.example .env
```

* برای `google_cse`: `GOOGLE_CSE_API_KEY` و `GOOGLE_CSE_ENGINE_ID` را از
  [Google Programmable Search](https://programmablesearchengine.google.com/) و
  [Google Cloud Console](https://console.cloud.google.com/) بگیرید.
* برای `serpapi`: `SERPAPI_API_KEY` را از [serpapi.com](https://serpapi.com/) بگیرید.
* برای `url_list` هیچ کلیدی لازم نیست؛ کافی است فایل `data/raw/manual_urls.csv` را با
  ستون `url` (و اختیاری `query`, `title`, `snippet`) بسازید و در `config.yaml` مقدار
  `search.engine` را روی `url_list` تنظیم کنید.

هیچ کلیدی داخل کد یا `config.yaml` نوشته نمی‌شود؛ همه از `.env` خوانده می‌شوند.

## تنظیمات (`config.yaml`)

مهم‌ترین بخش‌ها:

* `search.engine`: انتخاب موتور جستجو (`google_cse` | `serpapi` | `bing` | `url_list`).
* `search.date_range`: بازه سال انتشار (شمسی یا میلادی، با `calendar`).
* `sources.allowed_domains` / `blocked_domains` / `blocked_url_patterns`: فیلتر منابع.
* `scraper.*`: تأخیر بین درخواست‌ها، timeout، تعداد retry، user-agent، concurrency،
  حداکثر صفحات، رعایت `robots.txt`.
* `confidence_thresholds`: آستانه‌هایی که پایین‌تر از آن‌ها رکورد نیازمند بازبینی
  انسانی علامت می‌خورد.
* `llm.enabled`: فعال/غیرفعال‌سازی ماژول اختیاری استخراج با مدل زبانی.

عبارت‌های جستجو در `queries.txt` (هر خط یک عبارت، خطوط `#` نادیده گرفته می‌شوند) قابل
افزودن یا حذف هستند.

## اجرا

```bash
python main.py --mode search              # فقط جستجو و جمع‌آوری URL
python main.py --mode scrape              # دریافت و استخراج متن صفحات جمع‌آوری‌شده
python main.py --mode extract             # استخراج اشخاص/تخصص/دیدگاه
python main.py --mode export              # حذف تکرار، اعتبارسنجی و خروجی Excel
python main.py --mode all                 # اجرای کامل هر چهار مرحله
python main.py --mode all --max-results 100
python main.py --mode all --start-year 1380 --end-year 1405
python main.py --mode all --test-run      # اجرای آزمایشی محدود به چند URL
python main.py --mode all --resume        # ادامه از آخرین checkpoint
```

فایل خروجی نهایی در `data/processed/iran_capital_relocation_viewpoints.xlsx` ساخته
می‌شود و شامل شیت‌های `Viewpoints`، `Persons`، `Articles`، `Raw_Search_Results`،
`Duplicates`، `Errors` و `Summary` است.

## توقف و ادامه اجرا

هر مرحله (جستجو، دریافت صفحه، استخراج) پیشرفت خود را در `data/checkpoints/*.jsonl`
ذخیره می‌کند. با اجرای مجدد بدون `--resume`، checkpoint مربوط به همان مرحله پاک و از
نو شروع می‌شود؛ با `--resume`، URLهای قبلاً پردازش‌شده دوباره دریافت نمی‌شوند.

## اجرای تست‌ها

```bash
pytest -v
pytest --cov=. --cov-report=term-missing
```

تست‌ها شامل متن‌های نمونه فارسی (`tests/sample_texts.py`) برای بررسی استخراج نام،
تخصص، نقل‌قول و طبقه‌بندی دیدگاه (شامل نمونه‌های منفی مانند «امکان‌پذیر نیست») هستند.

## روش تحلیل متن (نسخه پایه)

نسخه پیش‌فرض کاملاً بدون نیاز به مدل زبانی کار می‌کند و بر ترکیب زیر مبتنی است:

1. **الگوهای متنی/عبارات منظم** برای تشخیص جملات معرفی گوینده («گفت»، «اظهار کرد»،
   «به گفته»، «[نام]، نماینده مجلس» و مشابه) در `extraction/person_extractor.py`.
2. **واژه‌نامه‌ها** (`extraction/lexicons.py`) برای تخصص، سمت، دلایل و مکان‌های پیشنهادی.
3. **Hazm** (در صورت نصب) برای تقسیم دقیق‌تر جملات؛ در نبود آن از تقسیم مبتنی بر
   نشانه‌های پایان جمله استفاده می‌شود.
4. **بررسی وجود نقل‌قول عیناً در متن مبدا** پیش از پذیرش آن (`processing/validator.py`).
5. **طبقه‌بندی دیدگاه چندمرحله‌ای** (نه صرفاً بر پایه یک کلمه کلیدی) در
   `extraction/viewpoint_extractor.py` که شرط، تمرکززدایی، انتقال اداری و جملات منفی
   را جداگانه بررسی می‌کند.

## نسخه پیشرفته اختیاری: استخراج ساختاریافته با مدل زبانی

ماژول `extraction/llm_extractor.py` یک مسیر جایگزین/مکمل برای استخراج دقیق‌تر است که
فقط با تنظیم `llm.enabled: true` در `config.yaml` و `LLM_API_KEY` /
`LLM_API_BASE_URL` در `.env` فعال می‌شود (سازگار با APIهای به سبک OpenAI Chat
Completions). ویژگی‌های ایمنی این ماژول:

* متن طولانی هر مقاله با `chunk_text()` بر اساس `llm.chunk_size_chars` تکه‌تکه می‌شود.
* خروجی مدل باید JSON معتبر مطابق Pydantic schema (`LLMExtractionResult`) باشد؛ در
  غیر این صورت رد می‌شود.
* در پرامپت صراحتاً از مدل خواسته شده سمت/تخصص/دیدگاه را حدس نزند.
* هر نقل‌قولی که عیناً در متن مقاله نباشد، قبل از تبدیل به `Statement` خالی می‌شود
  (`_validate_quote_against_source`).
* نتیجه هر chunk بر اساس هش محتوا در `llm.cache_dir` کش می‌شود تا هزینه/تعداد
  درخواست تکراری نشود؛ تعداد کل درخواست‌های هر اجرا با `llm.max_requests_per_run`
  محدود می‌شود.
* رکوردهای تولیدشده توسط مدل زبانی با اطمینان متوسط (۰.۵) علامت می‌خورند و در صورت
  رد نقل‌قول، `needs_manual_review` و `review_reason` مناسب تنظیم می‌شود.

برای توسعه بیشتر این نسخه می‌توان:
* از یک صف/batch API برای کاهش هزینه استفاده کرد.
* پرامپت را برای هر دسته دلیل (`extraction/lexicons.py`) با نمونه‌های few-shot غنی‌تر کرد.
* نتایج قواعد متنی و مدل زبانی را با یک لایه رأی‌گیری (ensemble) ترکیب کرد به‌جای
  صرفاً افزودن هر دو فهرست کنار هم.

## ملاحظات کیفیت پژوهشی

* هیچ تخصص یا سمتی حدس زده نمی‌شود؛ در نبود شواهد متنی مقدار `نامشخص` ثبت می‌شود.
* هر نقل‌قول مستقیم باید عیناً در متن مقاله موجود باشد، وگرنه در اعتبارسنجی رد/علامت
  می‌شود.
* هر رکورد ستون‌های `person_confidence`, `expertise_confidence`,
  `viewpoint_confidence`, `quote_attribution_confidence`, `needs_manual_review` و
  `review_reason` دارد تا موارد نامطمئن برای بازبینی انسانی مشخص باشند.
* داده‌های خام (مقالات و نتایج جستجو، حتی موارد تکراری/ناموفق) در شیت‌های جداگانه
  نگه داشته می‌شوند و چیزی حذف نمی‌شود.

## سازگاری با ویندوز

مسیرها با `pathlib` مدیریت می‌شوند و encoding تمام فایل‌ها UTF-8 است، بنابراین پروژه
روی ویندوز، لینوکس و مک بدون تغییر قابل اجراست.
