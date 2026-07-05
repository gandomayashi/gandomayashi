"""Loading review data and saving analysis outputs."""

from pathlib import Path

import pandas as pd


def load_reviews(input_path, text_column: str | None = None) -> tuple[pd.DataFrame, str]:
    """فایل اکسل نظرات را می‌خواند و ستون متن نظر را برمی‌گرداند.

    اگر ``text_column`` مشخص نشود، ابتدا دنبال ستون ``comment`` می‌گردد و در غیر
    این صورت اولین ستون فایل را به‌عنوان متن نظر در نظر می‌گیرد (سازگار با
    خروجی هر اسکرپر دیگری برای هر ایرلاین).
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"فایل ورودی پیدا نشد: {path}")

    df = pd.read_excel(path)
    if df.empty:
        raise ValueError(f"فایل ورودی خالی است: {path}")

    if text_column is None:
        text_column = "comment" if "comment" in df.columns else df.columns[0]
    if text_column not in df.columns:
        raise ValueError(f"ستون «{text_column}» در فایل ورودی وجود ندارد.")

    df = df.dropna(subset=[text_column]).copy()
    df[text_column] = df[text_column].astype(str)

    return df, text_column


def save_outputs(
    details_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_dir,
    trend_df: pd.DataFrame | None = None,
) -> Path:
    """جدول جزئیات، خلاصه و (در صورت وجود) روند زمانی را در یک فایل اکسل چندشیتی ذخیره می‌کند."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excel_path = output_dir / "feature_sentiment_report.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        details_df.to_excel(writer, sheet_name="جزئیات", index=False)
        summary_df.to_excel(writer, sheet_name="خلاصه ویژگی‌ها", index=False)
        if trend_df is not None and not trend_df.empty:
            trend_df.to_excel(writer, sheet_name="روند زمانی", index=False)

    print(f"خروجی اکسل ذخیره شد: {excel_path}")
    return excel_path
