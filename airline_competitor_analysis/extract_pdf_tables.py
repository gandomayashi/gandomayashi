"""
Extract the domestic-flights competitor tables (section 2-1 / tables 2-1-2
through 8-1-2) from Iran's Civil Aviation "Air Transport Statistics Yearbook"
PDF into clean CSVs that competitor_analysis.py can consume.

The source PDF stores Persian text per-word in reverse character order (a
common artifact of PDF generators that don't apply proper Unicode BiDi), so
company names come out of pypdf/pdfplumber looking like "ریا ناهام" instead
of "ماهان ایر". fix_persian_tokens() reverses each token and re-joins them in
reading order; a small MANUAL_NAME_FIXES table patches the handful of names
that come out wrong even after that (multi-letter reordering inside a single
glued token, which a token-level fix can't repair).

Usage:
    python extract_pdf_tables.py <path-to-yearbook.pdf> [--out DIR]
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import pdfplumber

PERSIAN_RANGE = re.compile(r"[؀-ۿ]")

# Canonical Persian -> English name, keyed by the *fixed* Persian string.
# Two entries are hand-corrected because a single glued token can't be fixed
# by token reversal alone (see docstring); the rest come straight out of
# fix_persian_tokens().
MANUAL_NAME_FIXES = {
    "فالی پرشیا": "فلای پرشیا",   # Fly Persia
    "آساجت": "آسا جت",            # Asa Jet
    "کیش اطلس خمین": "اطلس خمین کیش",  # Atlas Kish (Khomein) -- one row's
    "اطلس خمین": "اطلس خمین کیش",      # name wraps across a page break in
                                        # tables 2-1-2 / 8-1-2, scrambling
                                        # token order; normalize both variants.
}

NAME_EN = {
    "آتا": "ATA Airlines",
    "ماهان ایر": "Mahan Air",
    "وارش": "Varesh Airlines",
    "کیش ایر": "Kish Air",
    "کاسپین": "Caspian Airlines",
    "زاگرس": "Zagros Airlines",
    "کارون": "Karun Airlines",
    "ایران ایرتور": "Iran Airtour",
    "آسمان": "Iran Aseman Airlines",
    "ایران ایر": "Iran Air",
    "سپهران": "Sepehran Airlines",
    "تابان": "Taban Air",
    "چابهار": "Chabahar Airlines",
    "آوا": "Ava Airlines",
    "قشم ایر": "Qeshm Air",
    "فلای پرشیا": "Fly Persia",
    "ساها": "Saha Airlines",
    "پارس ایر": "Pars Air",
    "اروان": "Arvan Airlines",
    "معراج": "Meraj Airlines",
    "یزد ایر": "Yazd Air",
    "پویا ایر": "Pouya Air",
    "آسا جت": "Asa Jet",
    "اطلس خمین کیش": "Atlas Kish (Khomein)",
}
NAME_EN_NOSPACE = {fa.replace(" ", ""): (fa, en) for fa, en in NAME_EN.items()}


def fix_persian_tokens(tokens):
    """Reverse per-token character order + token order, then re-glue
    fragments that pdfplumber split off a single word (short leftover
    tokens of length <= 2, e.g. a lone final letter)."""
    reversed_tokens = [t[::-1] for t in tokens if t]
    reversed_tokens.reverse()
    if not reversed_tokens:
        return ""
    merged = [reversed_tokens[0]]
    for t in reversed_tokens[1:]:
        if len(merged[-1]) <= 2 or len(t) <= 2:
            merged[-1] += t
        else:
            merged.append(t)
    fixed = " ".join(merged)
    return MANUAL_NAME_FIXES.get(fixed, fixed)


def canonical_name(raw_persian_line_tokens):
    """Reconstruct the Persian name and look up its English label. Some PDF
    table cells lose the inter-word space during extraction (e.g. table
    4-1-2 yields "ماهانایر" instead of "ماهان ایر"); fall back to a
    space-insensitive match against the known name list before giving up."""
    fixed = fix_persian_tokens(raw_persian_line_tokens)
    if fixed in NAME_EN:
        return fixed, NAME_EN[fixed]
    nospace = fixed.replace(" ", "")
    if nospace in NAME_EN_NOSPACE:
        return NAME_EN_NOSPACE[nospace]
    return fixed, fixed


def split_row_tokens(line):
    """Split a whitespace-joined pdfplumber text line into (name_tokens,
    numeric_tokens), preserving numeric token order (numbers extract
    correctly; only Persian script is reversed)."""
    name_tokens, num_tokens = [], []
    for tok in line.split(" "):
        if not tok:
            continue
        if PERSIAN_RANGE.search(tok):
            name_tokens.append(tok)
        else:
            num_tokens.append(tok)
    return name_tokens, num_tokens


def to_number(s):
    s = s.replace(",", "").replace("/", ".")
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def extract_annual_by_company(pdf, out_dir):
    """Table 2-1-2: annual in/out flights, cargo(kg), mail(kg), passengers
    per company, across all airports, year 1403."""
    rows, row_name_tokens = [], []
    for page in pdf.pages[0:2]:
        text = page.extract_text() or ""
        for line in text.splitlines():
            name_tokens, nums = split_row_tokens(line)
            if name_tokens and not nums:
                # a company name that wrapped onto its own line, right after
                # the numeric row it belongs to -- append to the last row.
                # Guard against page furniture (titles/column headers, which
                # are long multi-word lines): a real wrap fragment is short.
                if rows and len(name_tokens) <= 2:
                    row_name_tokens[-1] += name_tokens
                    fa, en = canonical_name(row_name_tokens[-1])
                    rows[-1]["company_fa"], rows[-1]["company_en"] = fa, en
                continue
            if len(name_tokens) == 0 or len(nums) != 8:
                continue
            fa, en = canonical_name(name_tokens)
            (fo, fi, po, pi, co, ci, paso, pasi) = [to_number(n) for n in nums]
            rows.append({
                "company_fa": fa, "company_en": en,
                "flights_out": fo, "flights_in": fi,
                "mail_kg_out": po, "mail_kg_in": pi,
                "cargo_kg_out": co, "cargo_kg_in": ci,
                "passengers_out": paso, "passengers_in": pasi,
            })
            row_name_tokens.append(name_tokens)
            if fa == "مجموع":  # total row: end of this table
                write_csv(out_dir / "table_2-1-2_annual_by_company.csv", rows)
                return rows
    write_csv(out_dir / "table_2-1-2_annual_by_company.csv", rows)
    return rows


def extract_monthly_totals(pdf, out_dir):
    """Table 3-1-2: month-by-month totals (all companies combined),
    year 1403."""
    months_fa_order = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد",
                        "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
    text = pdf.pages[1].extract_text() or ""
    rows, mi = [], 0
    started = False
    for line in text.splitlines():
        if "لودج" in line and "3-1-2" in line:
            started = True
            continue
        if not started:
            continue
        name_tokens, nums = split_row_tokens(line)
        if len(name_tokens) == 0 or len(nums) != 8:
            continue
        if mi >= len(months_fa_order):
            break
        (fo, fi, po, pi, co, ci, paso, pasi) = [to_number(n) for n in nums]
        rows.append({
            "month_fa": months_fa_order[mi], "month_index": mi + 1,
            "flights_out": fo, "flights_in": fi,
            "mail_kg_out": po, "mail_kg_in": pi,
            "cargo_kg_out": co, "cargo_kg_in": ci,
            "passengers_out": paso, "passengers_in": pasi,
        })
        mi += 1
    write_csv(out_dir / "table_3-1-2_monthly_totals.csv", rows)
    return rows


def extract_yoy_comparison(pdf, page_indexes, out_name, metric_col, out_dir):
    """Generic extractor for the 1403-vs-1402 comparison tables (flights,
    passengers, cargo, mail): rank, company, count_1402, share_1402,
    count_1403, share_1403, growth_pct."""
    rows = []
    for pi in page_indexes:
        for table in pdf.pages[pi].extract_tables() or []:
            pending_name_tokens = []
            for row in table:
                cells = [c for c in row if c is not None and c.strip() != ""]
                if len(cells) == 1 and PERSIAN_RANGE.search(cells[0]):
                    # a name fragment wrapped onto its own row (page/row
                    # break splits a long company name from its numbers)
                    pending_name_tokens += cells[0].split(" ")
                    continue
                if len(cells) != 6 and len(cells) != 7:
                    continue
                if len(cells) == 6:
                    growth, share1403, count1403, share1402, count1402, rank = cells
                    name_raw = None
                else:
                    growth, share1403, count1403, share1402, count1402, name_raw, rank = cells
                if not re.match(r"^\d+$", rank.strip()):
                    continue
                name_tokens = (name_raw.split(" ") if name_raw else []) + pending_name_tokens
                pending_name_tokens = []
                if not name_tokens:
                    continue
                fa, en = canonical_name(name_tokens)
                rows.append({
                    "rank_1403": int(rank),
                    "company_fa": fa, "company_en": en,
                    f"{metric_col}_1402": to_number(count1402),
                    "share_1402_pct": to_number(share1402),
                    f"{metric_col}_1403": to_number(count1403),
                    "share_1403_pct": to_number(share1403),
                    "growth_pct": to_number(growth),
                })
    write_csv(out_dir / out_name, rows)
    return rows


def extract_airport_coverage(pdf, out_dir):
    """Table 8-1-2: number of airports served, 1403 vs 1402, growth %."""
    rows = []
    for table in pdf.pages[8].extract_tables() or []:
        for row in table:
            cells = [c for c in row if c is not None and c.strip() != ""]
            if len(cells) != 5:
                continue
            growth, a1403, a1402, name_raw, rank = cells
            if not re.match(r"^\d+$", rank.strip()):
                continue
            fa, en = canonical_name(name_raw.split(" "))
            rows.append({
                "rank_1403": int(rank),
                "company_fa": fa, "company_en": en,
                "airports_1403": to_number(a1403),
                "airports_1402": to_number(a1402),
                "growth_pct": to_number(growth),
            })
    write_csv(out_dir / "table_8-1-2_airport_coverage.csv", rows)
    return rows


def write_csv(path, rows):
    if not rows:
        print(f"WARNING: no rows extracted for {path.name}", file=sys.stderr)
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf_path")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with pdfplumber.open(args.pdf_path) as pdf:
        extract_annual_by_company(pdf, out_dir)
        extract_monthly_totals(pdf, out_dir)
        extract_yoy_comparison(pdf, [2, 3], "table_4-1-2_flights_yoy.csv", "flights", out_dir)
        extract_yoy_comparison(pdf, [4, 5], "table_5-1-2_passengers_yoy.csv", "passengers", out_dir)
        extract_yoy_comparison(pdf, [6], "table_6-1-2_cargo_yoy.csv", "cargo_tons", out_dir)
        extract_yoy_comparison(pdf, [7], "table_7-1-2_mail_yoy.csv", "mail_tons", out_dir)
        extract_airport_coverage(pdf, out_dir)


if __name__ == "__main__":
    main()
