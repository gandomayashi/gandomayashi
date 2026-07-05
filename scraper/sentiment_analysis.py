import pandas as pd
from transformers import pipeline

INPUT_FILE = "qeshm_air_reviews.xlsx"
OUTPUT_FILE = "qeshm_air_reviews_sentiment.xlsx"
TEXT_COLUMN = "comment"

df = pd.read_excel(INPUT_FILE)

# مدل BERT فارسی آموزش‌دیده روی چند دیتاست نظرات کاربران (خروجی سه‌کلاسه)
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="HooshvareLab/bert-fa-base-uncased-sentiment-multi",
    tokenizer="HooshvareLab/bert-fa-base-uncased-sentiment-multi",
)

LABEL_FA = {
    "negative": "منفی",
    "neutral": "خنثی",
    "positive": "مثبت",
}

comments = df[TEXT_COLUMN].fillna("").astype(str).tolist()

results = sentiment_pipeline(comments, truncation=True, max_length=512, batch_size=16)

df["احساس"] = [LABEL_FA.get(r["label"].lower(), r["label"]) for r in results]
df["اطمینان مدل"] = [round(r["score"], 3) for r in results]

df.to_excel(OUTPUT_FILE, index=False)

print(df["احساس"].value_counts())
print(f"\nنتایج در فایل {OUTPUT_FILE} ذخیره شد.")
