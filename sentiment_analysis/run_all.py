"""Run the sentiment pipeline for every airline reviews file in a folder.

Usage:
    python run_all.py
    python run_all.py --dir . --pattern "*_reviews.xlsx" --output-root outputs

هر فایلی که با الگوی --pattern مطابقت داشته باشد پردازش می‌شود؛ نام پوشه‌ی
خروجی و نام ایرلاین (برای عنوان نمودارها) از روی نام فایل ساخته می‌شوند
(مثلاً «taban_air_reviews.xlsx» -> پوشه‌ی «taban_air» و نام «taban air»).
اگر یک فایل خطا بدهد، پردازش بقیه‌ی فایل‌ها متوقف نمی‌شود.
"""

import argparse
from pathlib import Path

from pipeline import run_pipeline


def strip_reviews_suffix(file_stem: str) -> str:
    for suffix in ("_reviews", "_review"):
        if file_stem.endswith(suffix):
            return file_stem[: -len(suffix)]
    return file_stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the sentiment pipeline for every matching xlsx file in a folder")
    parser.add_argument("--dir", default=".", help="پوشه‌ی حاوی فایل‌های اکسل نظرات")
    parser.add_argument("--pattern", default="*_reviews.xlsx", help="الگوی نام فایل‌ها (glob)")
    parser.add_argument("--output-root", default="outputs", help="پوشه‌ی ریشه‌ای که زیرپوشه‌ی هر ایرلاین داخلش ساخته می‌شود")
    parser.add_argument(
        "--trend-freq", default="Q", choices=["M", "Q", "Y"],
        help="دوره‌ی زمانی برای تحلیل روند: M=ماهانه، Q=فصلی (پیش‌فرض)، Y=سالانه",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = Path(args.dir)
    files = sorted(input_dir.glob(args.pattern))

    if not files:
        print(f"هیچ فایلی با الگوی «{args.pattern}» در «{input_dir}» پیدا نشد.")
        return

    print(f"{len(files)} فایل پیدا شد: {', '.join(f.name for f in files)}")

    succeeded, failed = [], []
    for file_path in files:
        airline_slug = strip_reviews_suffix(file_path.stem)
        airline_name = airline_slug.replace("_", " ").strip()
        output_dir = Path(args.output_root) / airline_slug

        print(f"\n{'=' * 60}\nدر حال پردازش: {file_path.name}  ->  {output_dir}\n{'=' * 60}")
        try:
            run_pipeline(
                input_path=str(file_path),
                output_dir=str(output_dir),
                trend_freq=args.trend_freq,
                airline_name=airline_name,
            )
            succeeded.append(file_path.name)
        except Exception as error:  # یک فایل خراب نباید کل دسته را متوقف کند
            print(f"[خطا] پردازش «{file_path.name}» شکست خورد: {error}")
            failed.append(file_path.name)

    print(f"\n{'=' * 60}\nنتیجه‌ی نهایی: {len(succeeded)} موفق، {len(failed)} ناموفق")
    if failed:
        print("فایل‌های ناموفق: " + ", ".join(failed))


if __name__ == "__main__":
    main()
