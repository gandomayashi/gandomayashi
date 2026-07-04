from selenium import webdriver
from selenium.webdriver.chrome.options import Options

options = Options()
options.add_argument("--start-maximized")

driver = webdriver.Chrome(options=options)
driver.get("https://parvazhub.com/airline-review/qeshm-air")

input("Press Enter to close the browser...")
driver.quit()
