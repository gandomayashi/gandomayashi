# تحلیل نظرات مسافران ایرلاین‌ها (Skytrax)

این پوشه شامل ابزار تحلیل نظرات مسافران است که از فایل‌های اکسل استخراج‌شده از
Skytrax Airline Quality (ستون‌هایی مانند `comment`، `seat_comfort`،
`cabin_staff_service`، `food_and_beverages`، `inflight_entertainment`،
`ground_service`، `wifi_and_connectivity`، `value_for_money`،
`type_of_traveller`، `seat_type`، `date_flown`) خروجی می‌گیرد و یک داشبورد
HTML تعاملی و مستقل (بدون نیاز به اینترنت یا سرور) تولید می‌کند.

## محتوا

- **`analyze_and_plot.py`** (ابزار اصلیِ پژوهشی) — تمام فایل‌های `.xlsx` یک
  پوشه را می‌خواند (در صورت وجود چند فایل برای یک ایرلاین، جدیدترین را
  انتخاب می‌کند تا داده تکراری شمارش نشود) و ۲۰ نمودار PNG مستقل در
  `output/figures/` تولید می‌کند: ابر کلمات و واژه‌های پرتکرار، مقایسه و
  توزیع و همبستگی شاخص‌های امتیازی، سهم و امتیاز بر اساس نوع مسافر/کلاس
  پرواز، و روند زمانی بر اساس `date_flown` — بدون داشبورد یا HTML، فقط
  تصویر (مناسب استفاده در گزارش/مقاله پژوهشی).
- `process.py` / `template.html` + `builders.js` / `build_dashboard.py` —
  نسخهٔ داشبورد تعاملی HTML (اختیاری، در صورت نیاز به کاوش تعاملی داده).

## اجرا روی سیستم شما (مثلاً `D:\projects\skytrax\gandomayashi`)

```bash
pip install -r requirements.txt

# خروجی پژوهشی: فقط نمودارهای PNG (ابر کلمات، نمودار ستونی، روند زمانی)
python analyze_and_plot.py --data-dir "D:\projects\skytrax\gandomayashi" --out-dir ./output/figures

# اختیاری: داشبورد تعاملی HTML
python process.py --data-dir "D:\projects\skytrax\gandomayashi" --out-dir ./out
python build_dashboard.py --data-json ./out/data.json --out ./dashboard.html
```

اگر فایل جدیدی (ایرلاین پانزدهم و ...) به پوشه اضافه شود، کافی است دوباره
همین دستورها را اجرا کنید — اسکریپت به‌طور خودکار آن را شناسایی می‌کند (چه در
فهرست `FILE_TO_AIRLINE` باشد، چه نباشد که در این صورت نام ایرلاین از روی نام
فایل ساخته می‌شود).

## نمودارهای `analyze_and_plot.py` (پوشه `output/figures/`)

| فایل | محتوا |
|---|---|
| `01_wordcloud_overall.png` | ابر کلمات کل نظرات |
| `02_top_words_overall_bar.png` | نمودار ستونی ۳۰ واژه پرتکرار |
| `03_wordclouds_by_airline_grid.png` | ابر کلمات هر ایرلاین (شبکه ۱۲ تایی) |
| `04_top_words_by_airline_grid.png` | ۱۰ واژه پرتکرار هر ایرلاین |
| `05_overall_score_ranking.png` | رتبه‌بندی ایرلاین‌ها بر اساس میانگین کلی |
| `06_rating_heatmap_by_airline.png` | نقشه حرارتی ۷ شاخص امتیازی × ایرلاین |
| `07_rating_distributions_grid.png` | توزیع امتیاز (۱ تا ۵) هر شاخص |
| `08_rating_correlation_heatmap.png` | همبستگی بین ۷ شاخص امتیازی |
| `09_review_counts_by_airline.png` | تعداد نظرات هر ایرلاین |
| `10_traveller_type_counts.png` / `..._avg_ratings_heatmap.png` | سهم و امتیاز بر اساس نوع مسافر |
| `12_seat_type_counts.png` / `..._avg_ratings_heatmap.png` | سهم و امتیاز بر اساس کلاس پرواز |
| `11_seat_type_share_by_airline.png` / `13_traveller_type_share_by_airline.png` | سهم هر ایرلاین از کلاس‌ها/نوع مسافر |
| `14_time_trend_review_volume.png` | حجم نظرات در طول زمان |
| `15_time_trend_overall_score.png` | روند میانگین امتیاز کلی در طول زمان |
| `16_time_trend_by_metric_grid.png` | روند هر یک از ۷ شاخص در طول زمان |
| `17_time_trend_by_airline.png` | روند امتیاز کلی به تفکیک ۸ ایرلاین پرتکرار |
| `18_review_coverage_heatmap.png` | پوشش تعداد نظرات هر ایرلاین در هر سال |

## تب‌های داشبورد

1. **نمای کلی** — تعداد نظرات و رتبه‌بندی ایرلاین‌ها بر اساس میانگین کلی امتیاز
2. **تحلیل متن نظرات** — ابر کلمات و نمودار واژه‌های پرتکرار (کلی و به تفکیک
   هر ایرلاین)
3. **شاخص‌های امتیازی** — مقایسه ۷ شاخص (راحتی صندلی، خدمه پرواز، غذا و
   نوشیدنی، سرگرمی پروازی، خدمات زمینی، وای‌فای، ارزش پول) بین ایرلاین‌ها و
   توزیع هر شاخص
4. **نوع مسافر و کلاس پرواز** — سهم و میانگین امتیاز بر اساس نوع سفر
   (Business/Leisure/…) و کلاس صندلی
5. **روند زمانی** — حجم نظرات و میانگین امتیازها در طول زمان بر اساس
   `date_flown`، با امکان مقایسهٔ هم‌زمان چند ایرلاین
6. **جدول مقایسه** — جدول کامل و قابل مرتب‌سازی همهٔ ایرلاین‌ها
