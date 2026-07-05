from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import time

url = "https://parvazhub.com/airline-review/qeshm-air"

chrome_options = Options()
chrome_options.add_argument("--start-maximized")

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=chrome_options
)

driver.get(url)

# منتظر می‌مانیم تا حداقل یک نظر لود شود
WebDriverWait(driver, 20).until(
    EC.presence_of_element_located((By.CSS_SELECTOR, "div.eleven.wide.column"))
)

# کمی اسکرول تا نظرات بیشتری (در صورت لود تنبل) بارگذاری شوند
last_height = 0
for _ in range(10):
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(1.5)
    new_height = driver.execute_script("return document.body.scrollHeight;")
    if new_height == last_height:
        break
    last_height = new_height

review_elements = driver.find_elements(By.CSS_SELECTOR, "div.eleven.wide.column")

reviews = []
dates = []
star_counts = []
for el in review_elements:
    text = el.text.strip()
    if not text:
        continue

    # هر نظر داخل یک والد با id عددی منحصر‌به‌فرد است؛ تاریخ و امتیاز همان نظر
    # هم داخل همان والد قرار دارند، پس از نزدیک‌ترین والد دارای id شروع می‌کنیم
    try:
        container = el.find_element(By.XPATH, "./ancestor::*[@id][1]")
    except NoSuchElementException:
        container = None

    date_text = ""
    star_count = 0
    if container is not None:
        try:
            date_el = container.find_element(By.CSS_SELECTOR, "div.review-date")
            date_text = date_el.text.strip()
        except NoSuchElementException:
            pass

        lit_stars = container.find_elements(By.CSS_SELECTOR, "div.review-rate i.yellow")
        star_count = len(lit_stars)

    reviews.append(text)
    dates.append(date_text)
    star_counts.append(star_count)

driver.quit()

print(f"{len(reviews)} نظر پیدا شد.")

df = pd.DataFrame({"نظر": reviews, "تاریخ": dates, "امتیاز (ستاره)": star_counts})
df.to_excel("qeshm_air_reviews.xlsx", index=False)

print("نتایج در فایل qeshm_air_reviews.xlsx ذخیره شد.")
