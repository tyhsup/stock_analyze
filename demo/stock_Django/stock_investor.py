import os
import platform
import random
import re
import shutil
import time
import logging
from datetime import datetime, timedelta, date
from decimal import Decimal
from typing import Any, Dict, List, Optional
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import Select, WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from sqlalchemy import text

try:
    from . import mySQL_OP
except ImportError:
    try:
        from stock_Django import mySQL_OP
    except ImportError:
        import mySQL_OP

# --- 日誌設定 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("stock_investor_final.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- 常用 User-Agent 清單 ---
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/122.0.0.0 Safari/537.36"
]

class StockInvestorManager:
    def __init__(self) -> None:
        self.sql = mySQL_OP.OP_Fun()
        self.url = 'https://www.twse.com.tw/zh/trading/foreign/t86.html'

    def _to_decimal(self, val: Any) -> Decimal:
        """安全將字串或數值轉為 Decimal(18, 4) 相容數值。"""
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return Decimal("0")
        s = str(val).strip().replace(",", "").replace("--", "0")
        if not s or s in ("None", "nan", "NaN"):
            return Decimal("0")
        try:
            return Decimal(s)
        except Exception:
            return Decimal("0")

    def _save_to_investor_tw(self, df: pd.DataFrame, target_date_str: str, batch_size: int = 500) -> int:
        """
        將上市三大法人 DataFrame 轉換為標準英文欄位並批次寫入 stock_investor_tw。

        SQL 查詢邏輯：
        使用參數化 INSERT INTO stock_investor_tw ... ON DUPLICATE KEY UPDATE 確保冪等更新，
        每批次處理 500 筆資料並記錄超過 0.5 秒之 SQL 耗時。

        Returns:
            int: 實際寫入或更新之資料筆數。
        """
        if df is None or df.empty:
            return 0

        num_cols = len(df.columns)

        def col_series(idx: int, col_keywords: Optional[List[str]] = None) -> pd.Series:
            if col_keywords:
                for c in df.columns:
                    if all(k in str(c) for k in col_keywords):
                        return pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce").fillna(0)
            if idx < num_cols:
                return pd.to_numeric(df.iloc[:, idx].astype(str).str.replace(",", ""), errors="coerce").fillna(0)
            return pd.Series(0, index=df.index)

        num_ser = df["number"].astype(str).str.strip() if "number" in df.columns else df.iloc[:, 1].astype(str).str.strip()
        if "證券名稱" in df.columns:
            name_ser = df["證券名稱"].astype(str).str.strip()
        elif num_cols > 2:
            name_ser = df.iloc[:, 2].astype(str).str.strip()
        else:
            name_ser = pd.Series("", index=df.index)

        f_buy = col_series(3, ["外陸資買進股數"]) + col_series(6, ["外資自營商買進股數"])
        f_sell = col_series(4, ["外陸資賣出股數"]) + col_series(7, ["外資自營商賣出股數"])
        f_net = col_series(5, ["外陸資買賣超股數"]) + col_series(8, ["外資自營商買賣超股數"])

        t_buy = col_series(9, ["投信買進股數"])
        t_sell = col_series(10, ["投信賣出股數"])
        t_net = col_series(11, ["投信買賣超股數"])

        d_buy = col_series(13, ["自營商買進股數", "自行"]) + col_series(16, ["自營商買進股數", "避險"])
        d_sell = col_series(14, ["自營商賣出股數", "自行"]) + col_series(17, ["自營商賣出股數", "避險"])
        d_net = col_series(12, ["自營商買賣超股數"])

        tot_net = col_series(19, ["三大法人買賣超股數"])

        records: List[Dict[str, Any]] = []
        norm_date = target_date_str.replace("/", "-")
        for idx in range(len(df)):
            symbol = str(num_ser.iloc[idx]).strip()
            if not symbol:
                continue
            records.append({
                "date": norm_date,
                "number": symbol,
                "name": str(name_ser.iloc[idx]).strip()[:100],
                "foreign_buy": self._to_decimal(f_buy.iloc[idx]),
                "foreign_sell": self._to_decimal(f_sell.iloc[idx]),
                "foreign_net": self._to_decimal(f_net.iloc[idx]),
                "trust_buy": self._to_decimal(t_buy.iloc[idx]),
                "trust_sell": self._to_decimal(t_sell.iloc[idx]),
                "trust_net": self._to_decimal(t_net.iloc[idx]),
                "dealer_buy": self._to_decimal(d_buy.iloc[idx]),
                "dealer_sell": self._to_decimal(d_sell.iloc[idx]),
                "dealer_net": self._to_decimal(d_net.iloc[idx]),
                "total_net": self._to_decimal(tot_net.iloc[idx]),
            })

        if not records:
            return 0

        sql_upsert = text("""
            INSERT INTO `stock_investor_tw` (
                date, number, name,
                foreign_buy, foreign_sell, foreign_net,
                trust_buy, trust_sell, trust_net,
                dealer_buy, dealer_sell, dealer_net,
                total_net
            ) VALUES (
                :date, :number, :name,
                :foreign_buy, :foreign_sell, :foreign_net,
                :trust_buy, :trust_sell, :trust_net,
                :dealer_buy, :dealer_sell, :dealer_net,
                :total_net
            )
            ON DUPLICATE KEY UPDATE
                name = VALUES(name),
                foreign_buy = VALUES(foreign_buy),
                foreign_sell = VALUES(foreign_sell),
                foreign_net = VALUES(foreign_net),
                trust_buy = VALUES(trust_buy),
                trust_sell = VALUES(trust_sell),
                trust_net = VALUES(trust_net),
                dealer_buy = VALUES(dealer_buy),
                dealer_sell = VALUES(dealer_sell),
                dealer_net = VALUES(dealer_net),
                total_net = VALUES(total_net)
        """)

        start_ts = time.time()
        saved = 0
        with self.sql.engine.begin() as conn:
            for i in range(0, len(records), batch_size):
                chunk = records[i:i + batch_size]
                conn.execute(sql_upsert, chunk)
                saved += len(chunk)
        elapsed = time.time() - start_ts
        if elapsed > 0.5:
            logger.info(f"[SQL耗時] stock_investor_tw 批次寫入 {saved} 筆耗時 {elapsed:.2f} s")
        return saved

    def backfill_twse_to_investor_tw(self, start_date: Optional[str] = None) -> int:
        """
        從本地舊表 stock_investor 將尚未同步之上市籌碼紀錄回填至新表 stock_investor_tw，
        並順帶清除舊表早期誤寫為西元 1990 年以前（如民國年 0115）之異常資料列。

        Returns:
            int: 總計回填至 stock_investor_tw 之資料筆數。
        """
        total_backfilled = 0
        try:
            with self.sql.engine.begin() as conn:
                del_res = conn.execute(text("DELETE FROM stock_investor WHERE date < '1990-01-01'"))
                if del_res.rowcount and del_res.rowcount > 0:
                    logger.info(f"[清理] 已移除 stock_investor 中 {del_res.rowcount} 筆西元 1990 年以前之異常日期資料。")

            with self.sql.engine.connect() as conn:
                if start_date:
                    min_dt = start_date
                else:
                    row_new = conn.execute(
                        text("SELECT MAX(date) FROM stock_investor_tw WHERE number = '2330'")
                    ).fetchone()
                    if row_new and row_new[0]:
                        d_new = row_new[0] if hasattr(row_new[0], "strftime") else datetime.strptime(str(row_new[0]), "%Y-%m-%d").date()
                        min_dt = (d_new + timedelta(days=1)).strftime("%Y-%m-%d")
                    else:
                        min_dt = "2026-06-06"

                dates_rows = conn.execute(
                    text("""
                        SELECT DISTINCT date
                        FROM stock_investor
                        WHERE number = '2330' AND date >= :min_dt
                        ORDER BY date ASC
                    """),
                    {"min_dt": min_dt},
                ).fetchall()
                missing_dates = [
                    r[0].strftime("%Y-%m-%d") if hasattr(r[0], "strftime") else str(r[0])
                    for r in dates_rows if r[0]
                ]

            if not missing_dates:
                return 0

            logger.info(f"[Backfill] 偵測到 stock_investor_tw 缺少 {len(missing_dates)} 個上市交易日 ({missing_dates[0]} ~ {missing_dates[-1]})，開始本地無損回填...")
            for d_str in missing_dates:
                df_day = pd.read_sql(
                    text("SELECT * FROM stock_investor WHERE date = :dt"),
                    self.sql.engine,
                    params={"dt": d_str},
                )
                if not df_day.empty:
                    cnt = self._save_to_investor_tw(df_day, d_str)
                    total_backfilled += cnt
            logger.info(f"[Backfill] 本地回填完成，共補齊 {total_backfilled} 筆資料至 stock_investor_tw。")
        except Exception as e:
            logger.error(f"[Backfill] 回填 stock_investor_tw 發生錯誤: {e}")
        return total_backfilled

    def get_last_date(self) -> date:
        """
        查詢資料庫取得最後更新之「上市」三大法人資料日期。

        SQL 查詢邏輯：
        先確認本地舊表與新表是否同步，再限定查詢上市代表股 ('2330') 於 stock_investor_tw 之最大日期，
        防止上櫃 TPEx 先寫入當日資料而遮蔽上市排程。

        Returns:
            date: 資料庫中最新上市籌碼資料日期，若無紀錄則預設回傳 8 年前的日期。
        """
        self.backfill_twse_to_investor_tw()
        start_time = time.time()
        try:
            query = "SELECT MAX(date) FROM stock_investor_tw WHERE number = '2330'"
            with self.sql.engine.connect() as conn:
                result = conn.execute(text(query)).fetchone()
                if not result or not result[0]:
                    result = conn.execute(
                        text("SELECT MAX(date) FROM stock_investor WHERE number = '2330' AND date >= '1990-01-01'")
                    ).fetchone()
                elapsed = time.time() - start_time
                if elapsed > 0.5:
                    logger.warning(f"SQL execution took too long: {elapsed:.2f} s for query: {query}")
                if result and result[0]:
                    d_val = result[0]
                    if hasattr(d_val, 'strftime'):
                        return d_val
                    elif isinstance(d_val, str):
                        d_str = d_val.replace('/', '-')
                        return datetime.strptime(d_str, '%Y-%m-%d').date()
        except Exception as e:
            logger.error(f"查詢最後更新日期失敗: {e}")
        return (datetime.today() - timedelta(days=2920)).date()

    def get_twse_date(self, driver: webdriver.Edge) -> Optional[str]:
        """
        從 Edge 網頁中解析三大法人買賣超表格的當前日期資訊。

        工作原理：
        透過 XPath 定位報告標題中的民國日期字串，並將其轉換成西元格式。

        Args:
            driver: 已啟動的 Edge 網頁驅動程式。

        Returns:
            Optional[str]: 格式為 YYYY/MM/DD 的日期字串，解析失敗時回傳 None。
        """
        try:
            date_p = driver.find_element(By.XPATH, '//*[@id="reports"]/hgroup/h2/span[1]')
            date_t = re.split('年|月|日', date_p.text)
            year = str(int(date_t[0]) + 1911)
            month = date_t[1].zfill(2)
            day = date_t[2].zfill(2)
            return f"{year}/{month}/{day}"
        except Exception as e:
            logger.debug(f"解析網頁日期失敗: {e}")
            return None

    @staticmethod
    def _is_selenium_available() -> bool:
        """檢查執行環境是否具備可用之瀏覽器與驅動（防禦 Linux 容器無瀏覽器導致 Exit 127）。"""
        if platform.system() == "Windows":
            return True
        has_browser = bool(
            shutil.which("google-chrome")
            or shutil.which("chromium")
            or shutil.which("chromium-browser")
            or os.path.exists("/usr/bin/chromium")
        )
        has_driver = bool(shutil.which("chromedriver") or os.path.exists("/usr/bin/chromedriver"))
        return has_browser and has_driver

    def _fetch_via_twse_api(self, target_date: date) -> Optional[pd.DataFrame]:
        """
        透過證交所官方 T86 JSON API 快速抓取特定日期之三大法人買賣超資料。
        免啟動瀏覽器，相容 Linux 容器環境與高效向量化解析。
        回傳空 DataFrame 代表當日尚無資料或逢休市（不應降級 Selenium）；回傳 None 代表網路或 HTTP 異常。
        """
        import requests
        d_str = target_date.strftime('%Y%m%d')
        url = f"https://www.twse.com.tw/rwd/zh/fund/T86?date={d_str}&selectType=ALL&response=json"
        headers = {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code != 200:
                logger.warning(f"TWSE T86 API 回應狀態碼非 200 ({resp.status_code}) for {target_date}")
                return None
            res_json = resp.json()
            stat = str(res_json.get('stat', '')).strip()
            raw_data = res_json.get('data') or []
            fields = [str(f).strip() for f in (res_json.get('fields') or [])]

            if 'OK' not in stat.upper() or not raw_data or not fields:
                if 'OK' in stat.upper() or any(k in stat for k in ['查詢無資料', '很抱歉', '無符合條件', '沒有符合條件']):
                    logger.info(f"{target_date} 今日尚無資料或逢休市 (stat={stat or 'empty'})，跳過且不啟動 Selenium。")
                    return pd.DataFrame()
                logger.warning(f"TWSE T86 API 回傳異常狀態 ({stat}) for {target_date}")
                return None

            df = pd.DataFrame(raw_data, columns=fields)
            if len(df.columns) > 0:
                df.rename(columns={df.columns[0]: 'number'}, inplace=True)
            actual_date = target_date.strftime('%Y-%m-%d')
            df.insert(0, 'date', actual_date)

            df.replace(['', 'None', '--'], 0, inplace=True)
            num_cols = [c for c in df.columns if any(k in c for k in ['買', '賣', '超', '持股', '金額', '張數'])]
            for c in num_cols:
                df[c] = df[c].astype(str).str.replace(',', '').apply(pd.to_numeric, errors='coerce').fillna(0)

            return df
        except Exception as e:
            logger.warning(f"TWSE T86 API 抓取失敗 ({target_date}): {e}")
            return None

    def update_investor_data(self) -> None:
        """
        爬取缺失日期之上市三大法人數據並雙軌寫入 stock_investor 與 stock_investor_tw。
        優先以 TWSE 官方 JSON API 抓取；僅於網路異常且環境具備瀏覽器時降級至 Selenium。
        """
        start_date = self.get_last_date() + timedelta(days=1)
        now_date = datetime.today().date()

        if start_date > now_date:
            logger.info("上市三大法人資料已是最新。")
            return

        current_date = start_date
        while current_date <= now_date:
            if current_date.weekday() >= 5:
                current_date += timedelta(days=1)
                continue

            # --- 模式 1: 優先嘗試高速官方 JSON API ---
            df_api = self._fetch_via_twse_api(current_date)
            if df_api is not None:
                if not df_api.empty:
                    ad_str = current_date.strftime('%Y-%m-%d')
                    self._save_to_investor_tw(df_api, ad_str)
                    self.sql.upload_investor_bulk(df_api, 'stock_investor')
                    logger.info(f"[API 模式] {ad_str} 成功雙軌寫入 {len(df_api)} 筆上市法人資料。")
                time.sleep(random.uniform(2.0, 3.5))
                current_date += timedelta(days=1)
                continue

            # --- 模式 2: 僅在環境具備可用瀏覽器驅動時降級 Selenium ---
            if not self._is_selenium_available():
                logger.warning(f"{current_date} 官方 API 連線異常，且當前容器環境無可用 Chromium/ChromeDriver，安全略過 Selenium 降級。")
                current_date += timedelta(days=1)
                continue

            logger.info(f"官方 API 未取得數據，降級使用 Selenium 抓取 {current_date}...")
            driver = None
            try:
                options = webdriver.ChromeOptions()
                options.add_argument('--headless=new')
                options.add_argument('--disable-gpu')
                options.add_argument('--no-sandbox')
                options.add_argument('--disable-dev-shm-usage')
                options.add_argument('--blink-settings=imagesEnabled=false')
                options.add_argument(f'user-agent={random.choice(USER_AGENTS)}')

                if not shutil.which("google-chrome") and not shutil.which("chromium") and os.path.exists("/usr/bin/chromium"):
                    options.binary_location = "/usr/bin/chromium"

                driver = webdriver.Chrome(options=options)
                wait = WebDriverWait(driver, 20)
                driver.get(self.url)

                wait.until(EC.presence_of_element_located((By.NAME, 'yy')))
                Select(driver.find_element(By.NAME, 'yy')).select_by_value(str(current_date.year))
                Select(driver.find_element(By.NAME, 'mm')).select_by_value(str(current_date.month))
                Select(driver.find_element(By.NAME, 'dd')).select_by_value(str(current_date.day))
                Select(driver.find_element(By.NAME, 'selectType')).select_by_value('ALL')
                driver.find_element(By.CLASS_NAME, 'submit').click()

                select_all_btn = wait.until(EC.element_to_be_clickable((By.XPATH, '//*[@id="reports"]/hgroup/div/div[1]/select/option[5]')))
                select_all_btn.click()

                table_found = False
                for _ in range(15):
                    soup = BeautifulSoup(driver.page_source, "lxml")
                    table = soup.find('table')
                    if table and len(table.find_all('tr')) > 500:
                        table_found = True
                        break
                    time.sleep(1)

                if not table_found or "查詢無資料" in soup.text:
                    logger.info(f"{current_date} 證交所無資料，跳過。")
                    current_date += timedelta(days=1)
                    continue

                header_tr = table.find('thead').find_all('tr')[-1]
                ths = [th.get_text().strip() for th in header_tr.find_all('th')]
                ths.insert(0, 'date')

                rows = [[td.get_text().strip().replace(',', '') for td in tr.find_all('td')]
                        for tr in table.find('tbody').find_all('tr') if len(tr.find_all('td')) > 1]

                df = pd.DataFrame(rows)
                raw_actual = self.get_twse_date(driver) or current_date.strftime('%Y-%m-%d')
                actual_date = raw_actual.replace('/', '-')
                df.insert(0, 'date_temp', actual_date)
                df.columns = ths
                df.rename(columns={'證券代號': 'number'}, inplace=True)

                df.replace(['', 'None'], 0, inplace=True)
                num_cols = [c for c in df.columns if any(k in c for k in ['買', '賣', '超', '持股', '金額', '張數'])]
                df[num_cols] = df[num_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

                self._save_to_investor_tw(df, actual_date)
                self.sql.upload_investor_bulk(df, 'stock_investor')
                logger.info(f"[Selenium 模式] {actual_date} 成功雙軌寫入 {len(df)} 筆。")
                time.sleep(random.uniform(2.0, 4.0))

            except Exception as e:
                logger.error(f"{current_date} Selenium 異常: {e}")
                time.sleep(3)
            finally:
                if driver:
                    try:
                        driver.quit()
                    except Exception:
                        pass

            current_date += timedelta(days=1)

        logger.info("所有三大法人更新程序執行完畢。")

if __name__ == "__main__":
    manager = StockInvestorManager()
    manager.update_investor_data()