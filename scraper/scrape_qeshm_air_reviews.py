"""
Scrape user reviews for Qeshm Air from parvazhub.com using Selenium.

Reviews are rendered in `<div class="eleven wide column">` elements
(Semantic UI grid layout). Each review is saved as a single row/column
in the output CSV file.

Usage:
    python scrape_qeshm_air_reviews.py [--output reviews.csv] [--no-headless]
"""

import argparse
import csv
import time

from selenium import webdriver
from selenium.common.exceptions import (
    NoSuchElementException,
    StaleElementReferenceException,
    TimeoutException,
)
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

URL = "https://parvazhub.com/airline-review/qeshm-air"
REVIEW_SELECTOR = "div.eleven.wide.column"
LOAD_MORE_TEXT_CANDIDATES = ["بیشتر", "نمایش بیشتر", "مشاهده بیشتر", "load more", "more"]


def build_driver(headless: bool) -> webdriver.Chrome:
    options = Options()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1366,900")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
    return webdriver.Chrome(options=options)


def click_load_more_if_present(driver: webdriver.Chrome) -> bool:
    """Try to click a 'load more' button. Returns True if a click happened."""
    for text in LOAD_MORE_TEXT_CANDIDATES:
        try:
            xpath = f"//button[contains(., '{text}')] | //a[contains(., '{text}')]"
            button = driver.find_element(By.XPATH, xpath)
            if button.is_displayed() and button.is_enabled():
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
                button.click()
                return True
        except (NoSuchElementException, StaleElementReferenceException):
            continue
    return False


def load_all_reviews(driver: webdriver.Chrome, max_idle_rounds: int = 3, pause: float = 1.5) -> None:
    """Scroll down and click any 'load more' button until no new reviews appear."""
    last_count = 0
    idle_rounds = 0

    while idle_rounds < max_idle_rounds:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        clicked = click_load_more_if_present(driver)
        time.sleep(pause)

        current_count = len(driver.find_elements(By.CSS_SELECTOR, REVIEW_SELECTOR))
        if current_count > last_count:
            last_count = current_count
            idle_rounds = 0
        else:
            idle_rounds += 1

        if not clicked and idle_rounds >= max_idle_rounds:
            break


def scrape_reviews(url: str, headless: bool = True, timeout: int = 20) -> list[str]:
    driver = build_driver(headless)
    try:
        driver.get(url)

        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, REVIEW_SELECTOR))
        )

        load_all_reviews(driver)

        elements = driver.find_elements(By.CSS_SELECTOR, REVIEW_SELECTOR)
        reviews = []
        for el in elements:
            text = el.text.strip()
            if text:
                reviews.append(text)
        return reviews
    except TimeoutException:
        print(f"Timed out waiting for '{REVIEW_SELECTOR}' elements on {url}")
        return []
    finally:
        driver.quit()


def save_reviews_to_csv(reviews: list[str], output_path: str) -> None:
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["review"])
        for review in reviews:
            writer.writerow([review])


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Qeshm Air reviews from parvazhub.com")
    parser.add_argument("--output", default="qeshm_air_reviews.csv", help="Output CSV file path")
    parser.add_argument("--no-headless", action="store_true", help="Run Chrome with a visible window")
    args = parser.parse_args()

    reviews = scrape_reviews(URL, headless=not args.no_headless)
    print(f"Found {len(reviews)} reviews.")

    save_reviews_to_csv(reviews, args.output)
    print(f"Saved reviews to {args.output}")


if __name__ == "__main__":
    main()
