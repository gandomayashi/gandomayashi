"""Standalone dataset inspection script.

Scans every airline file in the configured input folder and writes a
diagnostic report to outputs/data_inspection_report.xlsx *before* any
cleaning happens, so data issues can be spotted up front.

Usage:
    python inspect_dataset.py
    python inspect_dataset.py --input-folder "D:/projects/skytrax/gandomayashi"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import RATING_COLUMNS, load_settings
from src.data_loader import read_single_file, derive_airline_name_from_filename, discover_input_files
from src.data_validator import (
    column_type_summary,
    rating_range_summary,
    schema_comparison,
    standardize_columns,
)
from src.data_cleaner import parse_flexible_date
from src.utils import ensure_dir, get_logger, setup_logging


def _traveller_type_summary(per_file: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for fname, df in per_file.items():
        if "type_of_traveller" not in df.columns:
            continue
        for value, count in df["type_of_traveller"].value_counts(dropna=False).items():
            rows.append({"source_file": fname, "type_of_traveller": value, "count": count})
    return pd.DataFrame(rows)


def _date_range_summary(per_file: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for fname, df in per_file.items():
        if "date_flown" not in df.columns:
            rows.append({"source_file": fname, "has_date_column": False})
            continue
        parsed = df["date_flown"].apply(parse_flexible_date)
        valid = parsed.dropna()
        rows.append(
            {
                "source_file": fname,
                "has_date_column": True,
                "n_valid_dates": len(valid),
                "n_invalid_dates": len(parsed) - len(valid),
                "min_date": valid.min() if not valid.empty else None,
                "max_date": valid.max() if not valid.empty else None,
            }
        )
    return pd.DataFrame(rows)


def _duplicate_summary(per_file: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for fname, df in per_file.items():
        if "comment" not in df.columns:
            rows.append({"source_file": fname, "duplicate_comments": None})
            continue
        n_dupes = int(df["comment"].fillna("").duplicated().sum())
        rows.append({"source_file": fname, "duplicate_comments": n_dupes, "n_rows": len(df)})
    return pd.DataFrame(rows)


def inspect_folder(input_folder: Path, output_path: Path) -> None:
    logger = get_logger()
    files = discover_input_files(input_folder)

    file_summary_rows = []
    column_summary_frames = []
    missing_frames = []
    rating_frames = []
    per_file_standardized: dict[str, pd.DataFrame] = {}
    per_file_columns: dict[str, list[str]] = {}
    error_rows = []
    head_rows = []

    for path in files:
        try:
            if path.suffix.lower() == ".csv":
                sheets_info = "n/a (csv)"
            else:
                sheets_info = ", ".join(pd.ExcelFile(path).sheet_names)

            raw_df = read_single_file(path)
            std_df = standardize_columns(raw_df.copy())
            per_file_standardized[path.name] = std_df
            per_file_columns[path.name] = list(std_df.columns)

            file_summary_rows.append(
                {
                    "source_file": path.name,
                    "airline_name": derive_airline_name_from_filename(path),
                    "format": path.suffix.lower().lstrip("."),
                    "sheets": sheets_info,
                    "n_rows": raw_df.shape[0],
                    "n_columns": raw_df.shape[1],
                }
            )

            col_summary = column_type_summary(std_df)
            col_summary.insert(0, "source_file", path.name)
            column_summary_frames.append(col_summary)

            miss = col_summary[["source_file", "column", "missing_count", "missing_percent"]]
            missing_frames.append(miss)

            r_summary = rating_range_summary(std_df, RATING_COLUMNS)
            r_summary.insert(0, "source_file", path.name)
            rating_frames.append(r_summary)

            head = std_df.head(5).copy()
            head.insert(0, "source_file", path.name)
            head_rows.append(head)

        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to inspect %s: %s", path.name, exc, exc_info=True)
            error_rows.append({"source_file": path.name, "error": str(exc)})

    file_summary = pd.DataFrame(file_summary_rows)
    column_summary = pd.concat(column_summary_frames, ignore_index=True) if column_summary_frames else pd.DataFrame()
    missing_values = pd.concat(missing_frames, ignore_index=True) if missing_frames else pd.DataFrame()
    rating_ranges = pd.concat(rating_frames, ignore_index=True) if rating_frames else pd.DataFrame()
    date_ranges = _date_range_summary(per_file_standardized)
    traveller_types = _traveller_type_summary(per_file_standardized)
    duplicate_summary = _duplicate_summary(per_file_standardized)
    schema_cmp = schema_comparison(per_file_columns) if per_file_columns else pd.DataFrame()
    errors_df = pd.DataFrame(error_rows) if error_rows else pd.DataFrame(columns=["source_file", "error"])
    head_preview = (
        pd.concat(head_rows, ignore_index=True, sort=False) if head_rows else pd.DataFrame()
    )

    ensure_dir(output_path.parent)
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        file_summary.to_excel(writer, sheet_name="file_summary", index=False)
        column_summary.to_excel(writer, sheet_name="column_summary", index=False)
        missing_values.to_excel(writer, sheet_name="missing_values", index=False)
        rating_ranges.to_excel(writer, sheet_name="rating_ranges", index=False)
        date_ranges.to_excel(writer, sheet_name="date_ranges", index=False)
        traveller_types.to_excel(writer, sheet_name="traveller_types", index=False)
        duplicate_summary.to_excel(writer, sheet_name="duplicate_summary", index=False)
        schema_cmp.to_excel(writer, sheet_name="schema_comparison", index=False)
        errors_df.to_excel(writer, sheet_name="errors", index=False)
        head_preview.to_excel(writer, sheet_name="head_preview", index=False)

    logger.info("Inspection report written to %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect raw airline review files.")
    parser.add_argument("--input-folder", type=str, default=None, help="Override input folder from settings.yaml")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Override output path (default: outputs/data_inspection_report.xlsx)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()
    setup_logging(settings.log_folder, settings.log_level)

    input_folder = Path(args.input_folder) if args.input_folder else settings.input_folder
    output_path = Path(args.output) if args.output else settings.output_folder / "data_inspection_report.xlsx"

    inspect_folder(input_folder, output_path)


if __name__ == "__main__":
    main()
