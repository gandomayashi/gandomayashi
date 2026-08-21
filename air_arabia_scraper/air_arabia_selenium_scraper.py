"""Airline review scraper for AirlineQuality (Skytrax) — Selenium 4 version.

Functionally equivalent to air_arabia_scraper.py (same output columns, same
page-range logic) but drives a real browser with Selenium 4 instead of
requests/BeautifulSoup. Review elements are located with the generic XPath
``//div[starts-with(@id, 'anchor')]`` (on the live site the unique per-review
anchor id is set on the review's inner `<div class="body">`, not on the
surrounding `<article>` tag) and every field inside a review is located with
an XPath relative to that element (leading ``.//``), so the script never
depends on a fixed anchor id or a fixed table row index.

Defaults to Air Arabia, but any airline listed on airlinequality.com can be
scraped by passing its URL slug, e.g.:

    python air_arabia_selenium_scraper.py --airline emirates

Note: unlike the requests version, Selenium has no direct access to HTTP
status codes, so 404 detection relies on the absence of review articles
after the page-load wait (see load_page()).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import logging
import os
import random
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

# --------------------------------------------------------------------------- #
# Configuration (kept in sync with air_arabia_scraper.py)
# --------------------------------------------------------------------------- #

# Default airline; override at runtime with --airline <slug> (see build_base_url()).
AIRLINE_SLUG = "air-arabia"
BASE_URL = "https://www.airlinequality.com/airline-reviews/air-arabia/page/{page_number}/"

START_PAGE = 1
END_PAGE = 21

STOP_ON_EMPTY_PAGE = True
SAVE_AFTER_EACH_PAGE = True
RESUME_FROM_EXISTING_FILE = True

OUTPUT_FILE = "air_arabia_reviews.xlsx"
LOG_FILE = "air_arabia_selenium_scraper.log"

HEADLESS = True
PAGE_LOAD_TIMEOUT = 30
ELEMENT_WAIT_TIMEOUT = 15
MIN_DELAY_SECONDS = 2.0
MAX_DELAY_SECONDS = 5.0

# Manual override for environments where Selenium Manager can't download a
# matching chromedriver (e.g. corporate proxy/firewall blocking
# storage.googleapis.com, or a brand-new Chrome release Selenium Manager
# doesn't know about yet). Set to an explicit chromedriver path, e.g.
# r"C:\WebDrivers\chromedriver.exe", to bypass Selenium Manager entirely.
CHROMEDRIVER_PATH: Optional[str] = os.environ.get("CHROMEDRIVER_PATH")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

REVIEW_ARTICLE_XPATH = "//div[starts-with(@id, 'anchor')]"
HEADER_XPATH = ".//h2[contains(@class, 'text_header')]"
COMMENT_XPATH = ".//div[contains(@class, 'text_content') and @itemprop='reviewBody']"
TABLE_ROWS_XPATH = ".//table//tr"
FILLED_STAR_XPATH = ".//span[contains(concat(' ', normalize-space(@class), ' '), ' fill ')]"

FIELD_MAPPING: Dict[str, str] = {
    "Type Of Traveller": "type_of_traveller",
    "Seat Type": "seat_type",
    "Date Flown": "date_flown",
    "Seat Comfort": "seat_comfort",
    "Cabin Staff Service": "cabin_staff_service",
    "Food & Beverages": "food_and_beverages",
    "Inflight Entertainment": "inflight_entertainment",
    "Ground Service": "ground_service",
    "Wifi & Connectivity": "wifi_and_connectivity",
    "Value For Money": "value_for_money",
}


def _normalize_title(title: str) -> str:
    """Collapse whitespace and casefold a rating-table title for comparison."""
    return " ".join(title.split()).strip().casefold()


_NORMALIZED_FIELD_LOOKUP: Dict[str, str] = {
    _normalize_title(key): key for key in FIELD_MAPPING
}


def _titles_match(expected_title: Optional[str], actual_title: Optional[str]) -> bool:
    """Check whether two page `<title>` values refer to the same airline.

    Used to detect the case where a page number goes past an airline's real
    review count and the site's pagination silently falls back to unrelated
    content (a different airline, or a site-wide archive) instead of
    returning an empty list. Permissive (returns True) when either title is
    missing, since there's nothing to compare against yet.
    """
    if not expected_title or not actual_title:
        return True
    return _normalize_title(expected_title) == _normalize_title(actual_title)


RATING_COLUMNS = [
    "seat_comfort",
    "cabin_staff_service",
    "food_and_beverages",
    "inflight_entertainment",
    "ground_service",
    "wifi_and_connectivity",
    "value_for_money",
]

OUTPUT_COLUMNS = [
    "description",
    "comment",
    "seat_comfort",
    "cabin_staff_service",
    "food_and_beverages",
    "inflight_entertainment",
    "ground_service",
    "wifi_and_connectivity",
    "value_for_money",
    "type_of_traveller",
    "seat_type",
    "date_flown",
    "review_id",
    "page_number",
    "source_url",
    "scraped_at",
]

LOG_COLUMNS = [
    "page_number",
    "page_url",
    "http_status",
    "reviews_found",
    "reviews_extracted",
    "status",
    "error_message",
    "scraped_at",
]

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

def setup_logging(log_file: str = LOG_FILE) -> None:
    """Configure root logging to write to both the console and a log file."""
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)


# --------------------------------------------------------------------------- #
# Driver / page loading
# --------------------------------------------------------------------------- #

def create_driver(headless: bool = HEADLESS) -> webdriver.Chrome:
    """Create a Chrome WebDriver instance.

    Uses Selenium Manager to resolve a matching chromedriver automatically.
    If CHROMEDRIVER_PATH (or the CHROMEDRIVER_PATH environment variable) is
    set, that driver binary is used directly instead, bypassing Selenium
    Manager entirely (useful when it can't reach storage.googleapis.com or
    doesn't yet recognize a brand-new Chrome release).
    """
    options = Options()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1920,1080")
    options.add_argument(f"user-agent={USER_AGENT}")
    options.add_argument("--lang=en-US")

    if CHROMEDRIVER_PATH:
        service = Service(executable_path=CHROMEDRIVER_PATH)
        driver = webdriver.Chrome(service=service, options=options)
    else:
        driver = webdriver.Chrome(options=options)

    driver.set_page_load_timeout(PAGE_LOAD_TIMEOUT)
    return driver


def load_page(driver: webdriver.Chrome, url: str) -> bool:
    """Navigate to a page and wait for review articles (or timeout) to appear.

    Returns True if at least one `anchor*` review element was found, False otherwise
    (used as the "page is empty / not found" signal, since Selenium does not
    expose the HTTP status code directly).
    """
    try:
        driver.get(url)
    except WebDriverException as exc:
        logger.error("Selenium failed to load %s: %s", url, exc)
        return False

    try:
        WebDriverWait(driver, ELEMENT_WAIT_TIMEOUT).until(
            EC.presence_of_element_located((By.XPATH, REVIEW_ARTICLE_XPATH))
        )
        return True
    except TimeoutException:
        return False


# --------------------------------------------------------------------------- #
# Text / field extraction helpers
# --------------------------------------------------------------------------- #

def clean_text(value: Optional[str]) -> Optional[str]:
    """Strip, collapse whitespace/blank lines and unescape HTML entities."""
    if value is None:
        return None
    text = html.unescape(str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_star_rating(rating_cell: Optional[WebElement]) -> Optional[int]:
    """Count filled star spans inside a rating cell using FILLED_STAR_XPATH."""
    if rating_cell is None:
        return None

    filled_stars = rating_cell.find_elements(By.XPATH, FILLED_STAR_XPATH)
    if not filled_stars:
        return None

    count = len(filled_stars)
    if not 1 <= count <= 5:
        logger.warning("Unexpected star count %s found in a rating cell", count)
    return count


def extract_review_table(review_element: WebElement) -> Dict[str, Optional[Any]]:
    """Extract header/value pairs from a review's rating table by row text.

    Rows are matched by their header cell's normalized text against
    FIELD_MAPPING, never by row index, so missing indicators do not shift
    later values into the wrong field.
    """
    rows = review_element.find_elements(By.XPATH, TABLE_ROWS_XPATH)
    extracted: Dict[str, Optional[Any]] = {}

    for row in rows:
        cells = row.find_elements(By.XPATH, "./td")
        if len(cells) < 2:
            continue

        header_cell, value_cell = cells[0], cells[1]
        header_classes = header_cell.get_attribute("class") or ""
        if "review-rating-header" not in header_classes:
            continue

        canonical_key = _NORMALIZED_FIELD_LOOKUP.get(_normalize_title(header_cell.text))
        if canonical_key is None:
            continue

        value_classes = value_cell.get_attribute("class") or ""
        if "review-rating-stars" in value_classes or "stars" in value_classes:
            value: Optional[Any] = extract_star_rating(value_cell)
        else:
            value = clean_text(value_cell.text)

        extracted[canonical_key] = value

    return {key: extracted.get(key) for key in FIELD_MAPPING}


def generate_review_id(
    description: Optional[str],
    comment: Optional[str],
    anchor_id: Optional[str] = None,
) -> str:
    """Generate a stable SHA-256 hash id for a review."""
    raw_value = f"{description or ''}|{comment or ''}"
    if anchor_id:
        raw_value = f"{raw_value}|{anchor_id}"
    return hashlib.sha256(raw_value.encode("utf-8")).hexdigest()


def parse_review(review_element: WebElement, page_number: int, page_url: str) -> Optional[Dict[str, Any]]:
    """Parse a single review WebElement into an output row.

    Returns None (and logs the error) instead of raising, so one malformed
    review never aborts the whole scrape.
    """
    try:
        headers = review_element.find_elements(By.XPATH, HEADER_XPATH)
        description = clean_text(headers[0].text) if headers else None

        comments = review_element.find_elements(By.XPATH, COMMENT_XPATH)
        comment = clean_text(comments[0].text) if comments else None

        table_data = extract_review_table(review_element)
        anchor_id = review_element.get_attribute("id")

        row: Dict[str, Any] = {
            "description": description,
            "comment": comment,
            "review_id": generate_review_id(description, comment, anchor_id),
            "page_number": page_number,
            "source_url": page_url,
            "scraped_at": datetime.now().isoformat(timespec="seconds"),
        }
        for title, column in FIELD_MAPPING.items():
            row[column] = table_data.get(title)

        return row
    except Exception:
        logger.error("Failed to parse a review on page %s", page_number, exc_info=True)
        return None


# --------------------------------------------------------------------------- #
# Page-level scraping
# --------------------------------------------------------------------------- #

def build_base_url(airline_slug: str) -> str:
    """Build the paginated review URL template for a given airline slug.

    The slug is the airline's identifier in the AirlineQuality URL, e.g.
    'air-arabia' for https://www.airlinequality.com/airline-reviews/air-arabia
    or 'emirates' for https://www.airlinequality.com/airline-reviews/emirates.
    """
    slug = airline_slug.strip().strip("/").lower()
    return f"https://www.airlinequality.com/airline-reviews/{slug}/page/{{page_number}}/"


def scrape_page(
    driver: webdriver.Chrome,
    page_number: int,
    base_url_template: str = BASE_URL,
    expected_title: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load a single page and parse all reviews on it.

    expected_title, when given, is the page `<title>` captured from an
    earlier successful page for this airline; if the current page's title
    doesn't match it, the page is treated as invalid (status
    "airline_mismatch") and its reviews are discarded, since this happens
    when a page number goes past the airline's real review count and the
    site falls back to unrelated content instead of a clean empty page.

    Returns (reviews, log_record). log_record["status"] is one of:
    "ok", "empty", "error", "airline_mismatch".
    """
    page_url = base_url_template.format(page_number=page_number)
    log_record: Dict[str, Any] = {
        "page_number": page_number,
        "page_url": page_url,
        "http_status": None,
        "reviews_found": 0,
        "reviews_extracted": 0,
        "status": "ok",
        "error_message": "",
        "scraped_at": datetime.now().isoformat(timespec="seconds"),
    }

    loaded = load_page(driver, page_url)
    if not loaded:
        log_record["status"] = "empty"
        logger.warning("Page %s: no reviews found at %s", page_number, page_url)
        return [], log_record

    page_title = driver.title or ""
    log_record["page_title"] = page_title

    review_elements = driver.find_elements(By.XPATH, REVIEW_ARTICLE_XPATH)
    log_record["reviews_found"] = len(review_elements)

    if not review_elements:
        log_record["status"] = "empty"
        logger.warning("Page %s: no reviews found at %s", page_number, page_url)
        return [], log_record

    if not _titles_match(expected_title, page_title):
        log_record.update(
            status="airline_mismatch",
            error_message=(
                f"Page title changed from '{expected_title}' to '{page_title}'. "
                "This page is likely past the airline's real review count and the "
                "site returned unrelated content; discarding it to avoid mixing in wrong data."
            ),
        )
        logger.error("Page %s: %s", page_number, log_record["error_message"])
        return [], log_record

    logger.info("Page %s: %s reviews found", page_number, len(review_elements))

    reviews: List[Dict[str, Any]] = []
    for element in review_elements:
        review = parse_review(element, page_number, page_url)
        if review is not None:
            reviews.append(review)

    log_record["reviews_extracted"] = len(reviews)
    logger.info("Page %s: %s reviews successfully extracted", page_number, len(reviews))
    return reviews, log_record


# --------------------------------------------------------------------------- #
# Persistence (identical to the requests version)
# --------------------------------------------------------------------------- #

def load_existing_reviews(filepath: str) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """Load previously scraped reviews (for resume/dedup) from an Excel file."""
    if not os.path.exists(filepath):
        return [], set()
    try:
        df = pd.read_excel(filepath, sheet_name="Reviews")
    except Exception as exc:
        logger.warning("Could not read existing file %s: %s", filepath, exc)
        return [], set()

    df = df.where(pd.notnull(df), None)
    records = df.to_dict(orient="records")
    ids = {str(record["review_id"]) for record in records if record.get("review_id")}
    return records, ids


def save_to_excel(reviews: List[Dict[str, Any]], log_records: List[Dict[str, Any]], filepath: str) -> None:
    """Write reviews + scraping log to an Excel workbook and apply formatting."""
    try:
        reviews_df = pd.DataFrame(reviews, columns=OUTPUT_COLUMNS)
        for column in RATING_COLUMNS:
            reviews_df[column] = pd.to_numeric(reviews_df[column], errors="coerce").astype("Int64")

        log_df = pd.DataFrame(log_records, columns=LOG_COLUMNS)

        with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
            reviews_df.to_excel(writer, sheet_name="Reviews", index=False)
            log_df.to_excel(writer, sheet_name="Scraping_Log", index=False)

        format_excel(filepath)
        logger.info("Saved %s reviews to %s", len(reviews), filepath)
    except Exception:
        logger.error("Failed to save Excel file %s", filepath, exc_info=True)


def format_excel(filepath: str) -> None:
    """Apply header/freeze/filter/width/wrap formatting to the workbook."""
    workbook = load_workbook(filepath)
    header_font = Font(bold=True)
    wrap_alignment = Alignment(wrap_text=True, vertical="top")

    for sheet_name in workbook.sheetnames:
        worksheet = workbook[sheet_name]
        if worksheet.max_row < 1:
            continue

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.font = header_font

        header_values = [cell.value for cell in worksheet[1]]
        for col_index, header_value in enumerate(header_values, start=1):
            column_letter = get_column_letter(col_index)

            if header_value == "comment":
                worksheet.column_dimensions[column_letter].width = 90
                for row_index in range(2, worksheet.max_row + 1):
                    worksheet.cell(row=row_index, column=col_index).alignment = wrap_alignment
            elif header_value == "description":
                worksheet.column_dimensions[column_letter].width = 40
            elif header_value in RATING_COLUMNS:
                worksheet.column_dimensions[column_letter].width = 18
                for row_index in range(2, worksheet.max_row + 1):
                    worksheet.cell(row=row_index, column=col_index).number_format = "0"
            else:
                max_length = max(
                    (len(str(cell.value)) for cell in worksheet[column_letter] if cell.value is not None),
                    default=10,
                )
                worksheet.column_dimensions[column_letter].width = min(max(max_length + 2, 12), 35)

    workbook.save(filepath)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for airline slug, page range and output paths."""
    parser = argparse.ArgumentParser(description="Scrape airline reviews from AirlineQuality (Skytrax) via Selenium.")
    parser.add_argument(
        "--airline",
        default=AIRLINE_SLUG,
        help=(
            "Airline slug as it appears in the AirlineQuality URL, e.g. "
            "'air-arabia', 'emirates', 'qatar-airways' (default: %(default)s)."
        ),
    )
    parser.add_argument("--start-page", type=int, default=START_PAGE, help="First page to scrape (default: %(default)s).")
    parser.add_argument("--end-page", type=int, default=END_PAGE, help="Last page to scrape (default: %(default)s).")
    parser.add_argument("--output", default=None, help="Output .xlsx path (default: '<airline>_reviews.xlsx').")
    parser.add_argument("--log-file", default=None, help="Log file path (default: '<airline>_selenium_scraper.log').")
    return parser.parse_args(argv)


def main() -> None:
    """Scrape an airline's reviews from --start-page to --end-page using Selenium."""
    args = parse_args()
    airline_slug = args.airline.strip().strip("/").lower()
    slug_key = airline_slug.replace("-", "_")
    output_file = args.output or f"{slug_key}_reviews.xlsx"
    log_file = args.log_file or f"{slug_key}_selenium_scraper.log"
    base_url_template = build_base_url(airline_slug)

    setup_logging(log_file)
    logger.info("Starting %s Selenium review scraper (pages %s-%s)", airline_slug, args.start_page, args.end_page)

    all_reviews: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    if RESUME_FROM_EXISTING_FILE and os.path.exists(output_file):
        existing_reviews, existing_ids = load_existing_reviews(output_file)
        all_reviews.extend(existing_reviews)
        seen_ids.update(existing_ids)
        logger.info("Resuming: %s existing reviews loaded from %s", len(existing_ids), output_file)

    log_records: List[Dict[str, Any]] = []
    expected_title: Optional[str] = None
    driver = create_driver()

    try:
        for page_number in range(args.start_page, args.end_page + 1):
            logger.info("Starting page %s of %s", page_number, args.end_page)
            reviews, log_record = scrape_page(driver, page_number, base_url_template, expected_title)
            log_records.append(log_record)

            if expected_title is None and log_record.get("page_title"):
                expected_title = log_record["page_title"]

            for review in reviews:
                review_id = review["review_id"]
                if review_id not in seen_ids:
                    seen_ids.add(review_id)
                    all_reviews.append(review)

            if SAVE_AFTER_EACH_PAGE:
                save_to_excel(all_reviews, log_records, output_file)

            if log_record["status"] == "airline_mismatch":
                logger.error("Page %s no longer matches '%s'. Stopping scraping.", page_number, airline_slug)
                break

            if log_record["status"] == "empty" and STOP_ON_EMPTY_PAGE:
                logger.warning("Page %s is empty. Stopping (STOP_ON_EMPTY_PAGE=True).", page_number)
                break

            if page_number < args.end_page:
                logger.info("Moving to page %s", page_number + 1)
                time.sleep(random.uniform(MIN_DELAY_SECONDS, MAX_DELAY_SECONDS))

        if not SAVE_AFTER_EACH_PAGE:
            save_to_excel(all_reviews, log_records, output_file)
    finally:
        driver.quit()

    logger.info("Scraping completed")
    logger.info("Total unique reviews: %s", len(all_reviews))


if __name__ == "__main__":
    main()
