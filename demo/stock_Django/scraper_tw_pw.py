import asyncio
from contextlib import closing
import pandas as pd
from playwright.sync_api import sync_playwright
from .mySQL_OP import OP_Fun
from .scraper_utils import smart_delay
import logging
from io import StringIO

logger = logging.getLogger(__name__)

def _safe_close_playwright(browser=None, context=None, page=None):
    """安全釋放 Playwright Page/Context/Browser 資源，降低殘留殭屍行程風險。"""
    for resource in (page, context, browser):
        if resource is not None:
            try:
                resource.close()
            except Exception:
                pass


def scrape_tw_financials_playwright(symbol, year, quarter):
    """使用 Playwright 模擬瀏覽器抓取 MOPS 財報 (mopsov 網域)"""
    roc_year = year - 1911
    urls = {
        'IS': "https://mops.twse.com.tw/mops/#/web/t164sb04",  # 損益
        'BS': "https://mops.twse.com.tw/mops/#/web/t164sb03",  # 資產
        'CF': "https://mops.twse.com.tw/mops/#/web/t164sb05"   # 現流
    }

    all_items = []

    with sync_playwright() as p:
        # 容器環境需加入 --no-sandbox 與 --disable-dev-shm-usage 防止 Chromium 啟動崩潰
        browser = None
        context = None
        page = None
        try:
            browser = p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            context = browser.new_context()
            context.set_default_timeout(30000)
            page = context.new_page()

            for stmt_type, url in urls.items():
                print(f"Scraping {stmt_type} for {symbol} {year}Q{quarter}...")
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=30000)

                    # 1. 偵測介面版本並處理「公司代號」
                    try:
                        page.wait_for_selector('input#companyId, input#co_id', timeout=20000)
                    except Exception:
                        print(f"DEBUG: Timeout waiting for company input on {stmt_type}")
                        continue

                    is_new_mops = page.locator('input#companyId').count() > 0
                    target_selector = 'input#companyId' if is_new_mops else 'input#co_id'
                    page.fill(target_selector, symbol)

                    # 2. 處理「年度/季別」：新版 SPA 需要點擊「自訂」標籤 (用 force=True 防止 .searchInfo 自動完成下拉遮擋)
                    if is_new_mops:
                        custom_btn = page.locator('label[for="dataType_2"], :text-is("自訂")')
                        if custom_btn.count() > 0:
                            custom_btn.first.click(force=True)
                            try:
                                page.locator('div:has-text("載入中...")').wait_for(state="hidden", timeout=15000)
                            except Exception:
                                pass
                    else:
                        if page.locator('select#isnew').count() > 0:
                            page.select_option('select#isnew', label="歷史資料")

                    smart_delay(0.5, 1)

                    # 3. 填寫年度與季別
                    page.wait_for_selector('input#year', timeout=5000)
                    page.fill('input#year', str(roc_year))
                    try:
                        page.select_option('select#season', value=str(quarter))
                    except Exception:
                        page.select_option('select#season', label=str(quarter))

                    # 4. 點擊「查詢」
                    if is_new_mops:
                        page.click('button#searchBtn', force=True)
                    else:
                        page.click('input[type="button"][value=" 查詢 "]')

                    # 5. 等待結果表格出現 (新版 MOPS SPA 表格可能不含 .hasBorder)
                    try:
                        page.wait_for_selector(
                            'table.hasBorder, table:has-text("會計項目"), table:has-text("項目"), :text-is("查無資料")',
                            timeout=15000,
                        )
                        if page.locator(':text-is("查無資料")').count() > 0:
                            print(f"DEBUG: No data found on MOPS for {symbol} {year}Q{quarter}")
                            continue
                    except Exception:
                        continue

                    # 6. 解析 HTML
                    data_list = page.evaluate("""
                        () => {
                            const hasBorder = Array.from(document.querySelectorAll('table.hasBorder'));
                            const tables = hasBorder.length > 0 ? hasBorder : Array.from(document.querySelectorAll('table'));
                            if (tables.length === 0) return [];
                            const mainTable = tables.find(t => t.innerText.includes('會計項目') || t.innerText.includes('項目')) ||
                                             tables.sort((a, b) => b.rows.length - a.rows.length)[0];
                            if (!mainTable) return [];
                            
                            return Array.from(mainTable.rows).map(row => {
                                const cells = Array.from(row.querySelectorAll('td'));
                                return cells.map(c => c.innerText.trim());
                            }).filter(r => r.length >= 2);
                        }
                    """)

                    if data_list:
                        item_count = 0
                        for cells in data_list:
                            item = cells[0].replace('\xa0', ' ').strip()
                            amount_val = cells[1].replace('\xa0', ' ').strip()

                            if not item or item in ["項目", "nan"] or "資產" in item or "損益" in item:
                                continue

                            try:
                                s = str(amount_val).replace(',', '').replace('(', '-').replace(')', '').strip()
                                if s == '-' or s == '':
                                    continue
                                amount = float(s)
                                all_items.append({
                                    'symbol': symbol, 'year': year, 'quarter': quarter,
                                    'statement_type': stmt_type, 'item_name': item, 'amount': amount
                                })
                                item_count += 1
                            except Exception:
                                continue
                        print(f"DEBUG: Successfully captured {item_count} items from {stmt_type}")

                except Exception as e:
                    print(f"DEBUG: Error scraping {stmt_type}: {e}")

                # 避免觸發反爬蟲
                smart_delay(3, 5)
        finally:
            _safe_close_playwright(browser=browser, context=context, page=page)

    return pd.DataFrame(all_items)


def scrape_tw_financials_multi(symbol, periods: list):
    """
    Efficiently scrape multiple periods for TW stock in one browser session.
    periods: list of (year, quarter) tuples.
    """
    urls = {
        'IS': "https://mopsov.twse.com.tw/mops/web/t164sb04",
        'BS': "https://mopsov.twse.com.tw/mops/web/t164sb03",
        'CF': "https://mopsov.twse.com.tw/mops/web/t164sb05"
    }
    all_items = []

    with sync_playwright() as p:
        browser = None
        context = None
        page = None
        try:
            browser = p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            context = browser.new_context()
            context.set_default_timeout(30000)
            page = context.new_page()

            for year, quarter in periods:
                roc_year = year - 1911
                for stmt_type, url in urls.items():
                    logger.info(f"Scraping {symbol} {year}Q{quarter} {stmt_type}...")
                    try:
                        page.goto(url, wait_until="domcontentloaded", timeout=30000)

                        # 偵測版本並填寫公司代號
                        try:
                            page.wait_for_selector('input#companyId, input#co_id', timeout=20000)
                        except Exception:
                            continue

                        is_new_mops = page.locator('input#companyId').count() > 0
                        target_selector = 'input#companyId' if is_new_mops else 'input#co_id'
                        page.fill(target_selector, symbol)

                        if is_new_mops:
                            custom_btn = page.locator('label[for="dataType_2"], :text-is("自訂")')
                            if custom_btn.count() > 0:
                                custom_btn.first.click(force=True)
                                try:
                                    page.locator('div:has-text("載入中...")').wait_for(state="hidden", timeout=15000)
                                except Exception:
                                    pass
                        else:
                            if page.locator('select#isnew').count() > 0:
                                page.select_option('select#isnew', label="歷史資料")

                        smart_delay(0.5, 1)
                        page.wait_for_selector('input#year', timeout=10000)
                        page.fill('input#year', str(roc_year))
                        try:
                            page.select_option('select#season', value=str(quarter))
                        except Exception:
                            page.select_option('select#season', label=str(quarter))

                        if is_new_mops:
                            page.click('button#searchBtn', force=True)
                        else:
                            page.click('input[type="button"][value=" 查詢 "]')

                        try:
                            page.wait_for_selector(
                                'table.hasBorder, table:has-text("會計項目"), table:has-text("項目"), :text-is("查無資料")',
                                timeout=15000,
                            )
                            if page.locator(':text-is("查無資料")').count() > 0:
                                logger.info(f"No data found on MOPS for {symbol} {year}Q{quarter} {stmt_type}")
                                continue
                        except Exception:
                            continue

                        data_list = page.evaluate("""
                            () => {
                                const hasBorder = Array.from(document.querySelectorAll('table.hasBorder'));
                                const tables = hasBorder.length > 0 ? hasBorder : Array.from(document.querySelectorAll('table'));
                                const mainTable = tables.find(t => t.innerText.includes('會計項目') || t.innerText.includes('項目')) ||
                                                 tables.sort((a, b) => b.rows.length - a.rows.length)[0];
                                if (!mainTable) return [];
                                return Array.from(mainTable.rows).map(row => {
                                    const cells = Array.from(row.querySelectorAll('td'));
                                    return cells.map(c => c.innerText.trim());
                                }).filter(r => r.length >= 2);
                            }
                        """)

                        if data_list:
                            for cells in data_list:
                                item = cells[0].replace('\xa0', ' ').strip()
                                amount_val = cells[1].replace('\xa0', ' ').strip()
                                if not item or item in ["項目", "nan"] or "資產" in item or "損益" in item:
                                    continue
                                try:
                                    s = str(amount_val).replace(',', '').replace('(', '-').replace(')', '').strip()
                                    if s == '-' or s == '':
                                        continue
                                    amount = float(s)
                                    all_items.append({
                                        'symbol': symbol, 'year': year, 'quarter': quarter,
                                        'statement_type': stmt_type, 'item_name': item, 'amount': amount
                                    })
                                except Exception:
                                    continue
                    except Exception as e:
                        logger.error(f"Error {symbol} {year}Q{quarter} {stmt_type}: {e}")
                    smart_delay(2, 4)  # Delay between types/periods
        finally:
            _safe_close_playwright(browser=browser, context=context, page=page)
    return pd.DataFrame(all_items)

if __name__ == "__main__":
    op = OP_Fun()
    # Manual test logic here if needed
    pass
