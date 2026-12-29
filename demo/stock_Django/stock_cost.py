import pandas as pd
import yfinance as yf
from .http_security import (
    create_secure_curl_session,
    create_secure_requests_session,
    get_tls_ca_bundle,
    is_yfinance_cooldown_active,
    safe_http_get,
    trigger_yfinance_cooldown,
)
from datetime import datetime, timedelta, date
import time
import random
import asyncio
import logging
import threading
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from filelock import FileLock  # 修正：使用標準的 filelock
try:
    # 優先嘗試 Django 項目下的絕對路徑匯入
    import stock_Django.mySQL_OP as mySQL_OP
except ImportError:
    try:
        # 嘗試相對路徑匯入 (當作為 Package 的一部分運行時)
        from . import mySQL_OP
    except (ImportError, ValueError):
        # 降級為直接匯入 (當在目錄內作為獨立腳本運行時)
        import mySQL_OP
try:
    from selenium import webdriver
    from bs4 import BeautifulSoup
except ImportError:
    webdriver = None
    BeautifulSoup = None
from sqlalchemy import text

# --- 日誌設定 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("stock_batch_update.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

from typing import List, Dict, Any, Optional

class StockCostManager:
    _instance = None
    _lock = None

    def __new__(cls, *args, **kwargs):
        """實作單例模式，確保全域共享同一個 Session 降低 429 機率。"""
        if cls._instance is None:
            import threading
            if cls._lock is None:
                cls._lock = threading.Lock()
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(StockCostManager, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """初始化 StockCostManager，設定資料庫連線並初始化表格。"""
        if getattr(self, '_initialized', False):
            return
            
        self.sql = mySQL_OP.OP_Fun()
        # 初始化持久化 Session
        self.http_session = create_secure_requests_session(retries=3, backoff_factor=1.0)
        
        # 專門為 yfinance 建立的 curl_cffi 模擬瀏覽器 Session（強制啟用 certifi TLS 驗證）
        try:
            self.curl_session = create_secure_curl_session(impersonate="chrome")
        except ImportError:
            self.curl_session = None
            logger.warning("curl_cffi 模組未安裝，無法為 yfinance 提供模擬瀏覽器 Session")
        
        # 非同步執行執行緒池
        self._executor = ThreadPoolExecutor(max_workers=10)
        self._loop = None 
        self._semaphore = None # 將在 async 語境中初始化為 Semaphore(5)
        
        # 使用者代理清單庫 (僅作備用，impersonate 已內建 Headers)
        self.user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36"
        ]
        
        # 跨進程限速協調 (Global 429 Lock)
        # 用於記錄 429 狀態，讓多個 Django Worker 能集體進入冷卻
        self._lock_path = Path(tempfile.gettempdir()) / "stock_cost_yf_429.lock"
        self._global_lock = FileLock(str(self._lock_path))
        
        self._initialized = True
        self._rotate_user_agent()

    def close(self) -> None:
        """顯式釋放資源，防止連線與執行緒池洩漏。"""
        if hasattr(self, '_executor'):
            self._executor.shutdown(wait=False)
        if hasattr(self, 'http_session'):
            self.http_session.close()
        logger.info("StockCostManager 資源已釋放")

    def __del__(self) -> None:
        """解構子：作為資源釋放的最後防線。"""
        try:
            self.close()
        except:
            pass

    def _check_global_cooling(self) -> bool:
        """檢查是否有跨容器全域 429 冷卻鎖存在 (Redis + 本機鎖)。"""
        return is_yfinance_cooldown_active(cooldown_seconds=300)

    def _set_global_cooling(self) -> None:
        """設置跨容器全域 429 冷卻標記 (300 秒)。"""
        trigger_yfinance_cooldown(ttl_seconds=300, reason="stock_cost_429")
        logger.warning("已設置跨容器全域 yfinance 429 冷卻鎖 (300s)")

    def _rotate_user_agent(self) -> None:
        """輪替 Session 的 User-Agent 以規避單一指紋封鎖。"""
        ua = random.choice(self.user_agents)
        self.http_session.headers.update({"User-Agent": ua})
        logger.info(f"已輪替 User-Agent: {ua[:30]}...")

    def _is_otc_stock(self, code: str) -> bool:
        """優先查詢 stocks_tw 主表判定是否為上櫃股票，缺漏時回退查詢 stock_cost。"""
        try:
            with self.sql.engine.connect() as conn:
                row = conn.execute(
                    text("SELECT market FROM stocks_tw WHERE symbol = :sym LIMIT 1"),
                    {'sym': str(code).strip().upper()}
                ).fetchone()
                if row and row[0]:
                    return str(row[0]).strip().lower() in ('otc', 'two')

                result = conn.execute(
                    text("SELECT COUNT(*) FROM stock_cost WHERE number = :num"),
                    {'num': f"{code}.TWO"}
                ).fetchone()
                if result and result[0] > 0:
                    return True
        except Exception:
            pass
        return False

    def _scrape_stock_codes(self, url: str) -> List[str]:
        """從 TWSE ISIN 頁面抓取 4 位數股票代碼的私有方法。

        Args:
            url (str): 要抓取的 TWSE 頁面 URL。

        Returns:
            List[str]: 抓取到的 4 位數股票代碼清單。
        """
        if not webdriver:
            logger.error("缺少 Selenium，無法執行抓取")
            return []
        
        options = webdriver.ChromeOptions()
        options.add_argument('--headless=new')
        options.add_argument('--disable-gpu')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        
        try:
            driver = webdriver.Chrome(options=options)
            driver.get(url)
            time.sleep(5) 
            soup = BeautifulSoup(driver.page_source, "lxml")
            tr = soup.find_all('tr')
            
            target_types = ['股票', '特別股', '創新板', 'ETF', '臺灣存託憑證(TDR)']
            current_type = ""
            stock_list = []
            for row in tr:
                tds = [td.get_text().strip() for td in row.find_all("td")]
                if len(tds) == 1:
                    current_type = "".join(tds[0].split())
                elif len(tds) == 7 and '　' in tds[0]:
                    if '有價證券代號' in tds[0]: continue
                    if current_type in target_types:
                        parts = tds[0].split('　')
                        data_number = parts[0].strip()
                        data_name = parts[1].strip() if len(parts) > 1 else ""
                        if 4 <= len(data_number) <= 6:
                            stock_list.append((data_number, data_name))
            driver.quit()
            return stock_list
        except Exception as e:
            logger.error(f"抓取 {url} 股票清單失敗: {e}")
            return []

    def _scrape_stock_codes_fast(self, url: str) -> List[str]:
        """[New] 使用 requests + BeautifulSoup 快速抓取股票代碼。
        
        Args:
            url (str): 要抓取的 TWSE 頁面 URL。
            
        Returns:
            List[str]: 抓取到的 4 位數股票代碼清單。
        """
        try:
            # 模仿瀏覽器 Headers
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
                "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7"
            }
            resp = safe_http_get(url, session=self.http_session, headers=headers, timeout=(5, 15))
            resp.raise_for_status()
            
            # 使用 CP950 解碼 (TWSE 網頁常用)
            resp.encoding = 'big5' 
            
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(resp.text, "lxml")
            tr = soup.find_all('tr')
            
            target_types = ['股票', '特別股', '創新板', 'ETF', '臺灣存託憑證(TDR)']
            current_type = ""
            stock_list = []
            for row in tr:
                tds = [td.get_text().strip() for td in row.find_all("td")]
                if len(tds) == 1:
                    current_type = "".join(tds[0].split())
                elif len(tds) >= 7 and '　' in tds[0]:
                    if '有價證券代號' in tds[0]: continue
                    if current_type in target_types:
                        parts = tds[0].split('　')
                        data_number = parts[0].strip()
                        data_name = parts[1].strip() if len(parts) > 1 else ""
                        if 4 <= len(data_number) <= 6:
                            stock_list.append((data_number, data_name))
            
            if not stock_list:
                raise ValueError("無法解析出有效的股票代碼")
                
            return stock_list
        except Exception as e:
            logger.warning(f"Fast Scraping 失敗 ({url}): {e}")
            return []

    def fetch_all_tw_stock_list(self, force_remote: bool = False) -> List[Dict[str, str]]:
        """
        獲取全台灣股票清單，優先以本地活躍清單 stocks_tw (status='active') 作為單一真理來源；
        若本地清單為空、過期 (>14 天) 或指定 force_remote=True，才抓取 ISIN 並回寫 stocks_tw。
        """
        all_stocks = []
        if not force_remote:
            try:
                with self.sql.engine.connect() as conn:
                    fresh_check = conn.execute(
                        text("""
                            SELECT COUNT(*), MAX(last_updated)
                            FROM stocks_tw
                            WHERE status = 'active'
                        """)
                    ).fetchone()
                    active_cnt = int(fresh_check[0] or 0) if fresh_check else 0
                    max_updated = fresh_check[1] if fresh_check else None
                    is_fresh = False
                    if active_cnt >= 1000 and max_updated is not None:
                        max_dt = pd.to_datetime(max_updated).to_pydatetime().replace(tzinfo=None)
                        if (datetime.now() - max_dt).days <= 14:
                            is_fresh = True

                    if is_fresh:
                        db_df = pd.read_sql(
                            text("SELECT symbol, name, market FROM stocks_tw WHERE status = 'active'"),
                            conn,
                        )
                        for _, row in db_df.iterrows():
                            sym = str(row['symbol']).strip()
                            mkt = str(row['market']).strip()
                            nm = str(row['name'] or '').strip()
                            suffix = ".TWO" if mkt.lower() in ("otc", "two") else ".TW"
                            all_stocks.append({"code": sym, "name": nm, "suffix": suffix, "market": mkt})
                        logger.info(f"已優先從活躍公司清單 stocks_tw 載入 {len(all_stocks)} 支台股清單")
                        return all_stocks
            except Exception as e_db:
                logger.warning(f"優先讀取本地 stocks_tw 失敗，轉向外部 ISIN 抓取: {e_db}")

        logger.info("正在從 TWSE/TPEx ISIN 抓取台股最新清單...")
        listed_url = 'https://isin.twse.com.tw/isin/C_public.jsp?strMode=2'
        otc_url = 'https://isin.twse.com.tw/isin/C_public.jsp?strMode=4'

        listed_codes = self._scrape_stock_codes_fast(listed_url) or self._scrape_stock_codes(listed_url)
        otc_codes = self._scrape_stock_codes_fast(otc_url) or self._scrape_stock_codes(otc_url)

        for code, name in listed_codes:
            all_stocks.append({"code": str(code).strip(), "name": str(name).strip(), "suffix": ".TW", "market": "sii"})
        for code, name in otc_codes:
            all_stocks.append({"code": str(code).strip(), "name": str(name).strip(), "suffix": ".TWO", "market": "otc"})

        if not all_stocks:
            logger.warning("外部清單抓取皆無回傳，啟動資料庫本地 stocks_tw 回退機制...")
            try:
                db_query = "SELECT symbol, name, market FROM stocks_tw WHERE status = 'active'"
                with self.sql.engine.connect() as conn:
                    db_df = pd.read_sql(text(db_query), conn)
                    for _, row in db_df.iterrows():
                        sym = str(row['symbol']).strip()
                        mkt = str(row['market']).strip()
                        nm = str(row['name'] or '').strip()
                        suffix = ".TWO" if mkt.lower() in ("otc", "two") else ".TW"
                        all_stocks.append({"code": sym, "name": nm, "suffix": suffix, "market": mkt})
                logger.info(f"已從本地資料庫 stocks_tw 載入 {len(all_stocks)} 支股票清單")
            except Exception as e_db:
                logger.error(f"從本地資料庫載入股票清單失敗: {e_db}")

        return all_stocks

    def fetch_latest_stock_list(self):
        """保持向後相容性，原本只回傳上市代碼"""
        listed_url = 'https://isin.twse.com.tw/isin/C_public.jsp?strMode=2'
        return [item[0] for item in self._scrape_stock_codes(listed_url)]

    def get_stock_stats(self, table_name: str, ticker: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """獲取資料庫中各股票的統計資料 (最後日期、最早日期、筆數)。

        Args:
            table_name (str): 要查詢的資料表名稱.
            ticker (Optional[str]): 指定的股票代碼。

        Returns:
            Dict[str, Dict[str, Any]]: 以股票代碼為鍵，統計資料為值的字典。
        """
        where_clause = ""
        params = {}
        if ticker:
            where_clause = " WHERE number = :ticker "
            params = {'ticker': ticker}
            
        query = f"""
            SELECT number, 
                   MAX(Date) as last_date, 
                   MIN(Date) as first_date, 
                   COUNT(*) as row_count 
            FROM {table_name} 
            {where_clause}
            GROUP BY number
        """
        try:
            with self.sql.engine.connect() as conn:
                df = pd.read_sql(text(query), conn, params=params)
                return df.set_index('number').to_dict('index')
        except Exception as e:
            logger.warning(f"獲取 {table_name} 統計失敗 (可能表格尚無資料): {e}")
            return {}

    def _fetch_prices(self, tickers: List[str], period: Optional[str] = None, 
                      start: Optional[str] = None, end: Optional[str] = None,
                      retry_count: int = 0) -> pd.DataFrame:
        """私有輔助方法：嘗試多個來源抓取股價 (Resilient Fetch)。

        Args:
            tickers (List[str]): 股票代碼清單。
            period (Optional[str]): 抓取期間 (如 '1d', 'max')。
            start (Optional[str]): 開始日期 (YYYY-MM-DD)。
            end (Optional[str]): 結束日期 (YYYY-MM-DD)。
            retry_count (int): 目前重試次數。

        Returns:
            pd.DataFrame: 抓取到的股價資料。
        """
        # 0. 若已在全域冷卻狀態，直接避開 Yahoo Finance（降低連帶封鎖風險）
        if self._check_global_cooling():
            logger.warning(f"系統處於全域 429 冷卻中，跳過本次 Yahoo Finance 抓取 {tickers[:3]}")
            return pd.DataFrame()

        # 1. 嘗試 yfinance (優先使用持久化 session)
        try:
            params = {
                "tickers": tickers,
                "interval": "1d",
                "auto_adjust": True,
                "group_by": 'ticker',
                "progress": False,
                "threads": False,             
                "repair": True,
                "timeout": 20
            }
            if self.curl_session:
                params["session"] = self.curl_session
                
            if start: params["start"] = start
            if end: params["end"] = end
            if not start and period: params["period"] = period
            
            data = yf.download(**params)
            
            if not data.empty:
                if len(tickers) == 1 and not isinstance(data.columns, pd.MultiIndex):
                    data.columns = pd.MultiIndex.from_product([[tickers[0]], data.columns])
                return data
            
        except Exception as e:
            msg = str(e)
            if any(key in msg for key in ["Rate limited", "429", "Too Many Requests"]):
                # 遭受官方限速，設置全域冷卻標記
                self._set_global_cooling()
                
                if retry_count < 2:
                    # 加入 隨機抖動 (Jitter) 以打散併發重試
                    wait_base = 60 if "max" not in (period or "") else 120
                    jitter = random.uniform(0.8, 1.2) # 20% 的隨機抖動
                    wait_time = int(wait_base * jitter * (retry_count + 1))
                    
                    logger.warning(f"偵測到 YFRateLimitError for {tickers}。Jitter 冷卻 {wait_time}s ({retry_count+1}/2)")
                    time.sleep(wait_time)
                    self._rotate_user_agent()
                    return self._fetch_prices(tickers, period, start, end, retry_count + 1)
                else:
                    logger.error(f"達到最大重試次數，YF 依然限速 for {tickers}")
            else:
                logger.warning(f"yfinance Download Error for {tickers}: {e}")

        # 2. 如果 yf 失敗或為空，嘗試 yahooquery (備援)
        try:
            from yahooquery import Ticker
            t = Ticker(tickers, verify=get_tls_ca_bundle(), session=self.http_session)
            
            yq_params = {"interval": '1d'}
            if start: yq_params["start"] = start
            if end: yq_params["end"] = end
            if not start and period: yq_params["period"] = period
            
            history = t.history(**yq_params)
            
            if not history.empty and isinstance(history, pd.DataFrame):
                logger.info(f"YahooQuery Fallback Success for {tickers}")
                history = history.reset_index()
                history = history.rename(columns={
                    'symbol': 'ticker', 'date': 'Date',
                    'adjclose': 'Close', 'adj_close': 'Close',
                    'open': 'Open', 'high': 'High', 'low': 'Low', 'volume': 'Volume'
                })
                pivoted = history.pivot(index='Date', columns='ticker')
                pivoted = pivoted.swaplevel(0, 1, axis=1).sort_index(axis=1)
                return pivoted
        except Exception as e2:
            logger.warning(f"YahooQuery Fallback Error for {tickers}: {e2}")
        
        # 3. 如果是台股，嘗試 TWSE 直接抓取 (最後手段)
        if isinstance(tickers, list) and len(tickers) == 1:
            sym = tickers[0]
            if sym.endswith('.TW'):
                try:
                    num = sym.split('.')[0]
                    target_date = start if start else datetime.now().strftime('%Y%m%d')
                    target_date = target_date.replace('-', '').replace('/', '')
                    url = f"https://www.twse.com.tw/exchangeReport/STOCK_DAY?stockNo={num}&date={target_date}"
                    
                    logger.info(f"Trying TWSE Direct Fallback for {sym}")
                    resp = self.http_session.get(url, timeout=15)
                    if resp.status_code == 200:
                        json_data = resp.json()
                        if json_data.get('stat') == 'OK':
                            data_list = json_data['data']
                            df_twse = pd.DataFrame(data_list, columns=json_data['fields'])
                            def convert_date(d_str):
                                parts = d_str.split('/')
                                return f"{int(parts[0]) + 1911}-{parts[1]}-{parts[2]}"
                            df_twse['Date'] = pd.to_datetime(df_twse['日期'].apply(convert_date))
                            for col in ['開盤價', '最高價', '最低價', '收盤價', '成交股數']:
                                df_twse[col] = df_twse[col].str.replace(',', '').apply(pd.to_numeric, errors='coerce')
                            df_twse = df_twse.rename(columns={'開盤價':'Open','最高價':'High','最低價':'Low','收盤價':'Close','成交股數':'Volume'})
                            df_twse = df_twse.dropna(subset=['Close'])[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
                            df_twse['ticker'] = sym
                            pivoted = df_twse.pivot(index='Date', columns='ticker').swaplevel(0, 1, axis=1).sort_index(axis=1)
                            return pivoted
                except Exception as e_twse:
                    logger.error(f"TWSE Direct Fallback failed for {sym}: {e_twse}")

            elif sym.endswith('.TWO'):
                try:
                    num = sym.split('.')[0]
                    target_date = start if start else datetime.now().strftime('%Y/%m/%d')
                    target_date = target_date.replace('-', '/')
                    # 轉換西元日期為民國年格式 (e.g. 2026/06/12 -> 115/06/12)
                    parts = target_date.split('/')
                    if len(parts) == 3 and int(parts[0]) > 1911:
                        roc_year = int(parts[0]) - 1911
                        target_date = f"{roc_year}/{parts[1]}/{parts[2]}"
                    tpex_url = f"https://www.tpex.org.tw/web/stock/aftertrading/daily_trading_info/st43_result.php?d={target_date}&stkno={num}"
                    
                    logger.info(f"Trying TPEx Direct Fallback for {sym}")
                    resp = self.http_session.get(tpex_url, timeout=15)
                    if resp.status_code == 200:
                        json_data = resp.json()
                        if json_data.get('aaData'):
                            cols = ['日期', '成交仟股', '成交仟元', '開盤', '最高', '最低', '收盤', '漲跌', '筆數']
                            df_tpex = pd.DataFrame(json_data['aaData'], columns=cols[:len(json_data['aaData'][0])])
                            def convert_tpex_date(d_str):
                                parts = d_str.strip().split('/')
                                return f"{int(parts[0]) + 1911}-{parts[1]}-{parts[2]}"
                            df_tpex['Date'] = pd.to_datetime(df_tpex['日期'].apply(convert_tpex_date))
                            for col in ['開盤', '最高', '最低', '收盤', '成交仟股']:
                                if col in df_tpex.columns:
                                    df_tpex[col] = df_tpex[col].astype(str).str.replace(',', '').apply(pd.to_numeric, errors='coerce')
                            df_tpex = df_tpex.rename(columns={'開盤':'Open','最高':'High','最低':'Low','收盤':'Close','成交仟股':'Volume'})
                            df_tpex = df_tpex.dropna(subset=['Close'])[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
                            df_tpex['ticker'] = sym
                            pivoted = df_tpex.pivot(index='Date', columns='ticker').swaplevel(0, 1, axis=1).sort_index(axis=1)
                            return pivoted
                except Exception as e_tpex:
                    logger.error(f"TPEx Direct Fallback failed for {sym}: {e_tpex}")

        logger.error(f"All price sources failed for {tickers}.")
        return pd.DataFrame()

    async def _fetch_prices_async(self, *args, **kwargs) -> pd.DataFrame:
        """非同步包裝器，配合 Semaphore 強制限制併發數。"""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(5)
            
        async with self._semaphore:
            # 在 ThreadPool 中執行原本的同步抓取邏輯
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self._executor, 
                lambda: self._fetch_prices(*args, **kwargs)
            )

    def update_single_ticker(self, ticker: str) -> bool:
        """更新單一股票的股價資料 (增量更新)。

        Args:
            ticker (str): 股票代碼。

        Returns:
            bool: 更新是否成功。
        """
        ticker = ticker.upper()
        # 1. 判斷市場與資料表
        is_tw = ticker.isdigit() or ".TW" in ticker or ".TWO" in ticker
        table_name = 'stock_cost' if is_tw else 'stock_cost_us'
        
        # 規範代號 (台股補全: 查表判斷上市或上櫃)
        if is_tw and not (ticker.endswith('.TW') or ticker.endswith('.TWO')):
            if self._is_otc_stock(ticker):
                ticker = f"{ticker}.TWO"
            else:
                ticker = f"{ticker}.TW"

        # 2. 獲取資料庫中的最後日期
        stats = self.get_stock_stats(table_name, ticker)
        start_date = None
        period_param = "30d"
        
        if ticker in stats:
            last_date = stats[ticker]['last_date']
            if isinstance(last_date, str):
                last_date = pd.to_datetime(last_date)
            
            # 如果最後日期是今天或未來，則不需要更新
            if last_date.date() >= date.today():
                logger.info(f"單一更新 {ticker}: 資料已是最新 ({last_date.date()})，跳過抓取")
                return True

            # 從最後日期的隔天開始抓
            start_date = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
            logger.info(f"單一更新 {ticker}: 偵測到最後日期 {last_date.date()}，從 {start_date} 開始抓取")
        else:
            period_param = "max"
            logger.info(f"單一更新 {ticker}: 資料庫無紀錄，採用 max 模式")

        # 3. 抓取資料
        try:
            data = self._fetch_prices([ticker], period=period_param, start=start_date)
            if data.empty:
                logger.warning(f"單一更新 {ticker} 抓取失敗或無新資料")
                return False

            # 4. 資料處理與上傳
            # 資料結構標準化 (確保為 Ticker, Metric)
            if isinstance(data.columns, pd.MultiIndex):
                ticker_key = ticker # Already upper/checked
                if ticker_key in data.columns.get_level_values(0).unique():
                    stock_df = data[ticker_key].copy()
                else:
                    logger.warning(f"單一更新 {ticker}: 資料層級中找不到該代號")
                    return False
            else:
                stock_df = data.copy()

            stock_df = stock_df.loc[:, ~stock_df.columns.duplicated(keep='first')]
            stock_df = stock_df.dropna()
            
            if stock_df.empty:
                logger.info(f"單一更新 {ticker} 無新交易日資料")
                return True

            stock_df.reset_index(inplace=True)
            if 'index' in stock_df.columns: stock_df = stock_df.rename(columns={'index': 'Date'})
            stock_df.insert(0, 'number', ticker)
            
            # Ensure index is not MultiIndex now
            if isinstance(stock_df.columns, pd.MultiIndex):
                stock_df.columns = stock_df.columns.get_level_values(0)

            final_cols = ['number', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            stock_df = stock_df[[c for c in final_cols if c in stock_df.columns]]

            self.sql.upload_all(stock_df, table_name)
            logger.info(f"單一更新 {ticker} 成功上傳 {len(stock_df)} 筆資料")
            return True
        except Exception as e:
            logger.error(f"單一更新 {ticker} 失敗: {e}")
            return False

    def _process_and_upload_batch(self, data: pd.DataFrame, symbols: List[str], table_name: str):
        """處理抓取到的批量資料並上傳。"""
        if data.empty:
            return

        for symbol in symbols:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if symbol in data.columns.get_level_values(0).unique():
                        stock_df = data[symbol].copy()
                    else:
                        continue
                else:
                    stock_df = data.copy() if len(symbols) == 1 else pd.DataFrame()
                
                if stock_df.empty: continue
                
                stock_df = stock_df.loc[:, ~stock_df.columns.duplicated(keep='first')]
                stock_df = stock_df.dropna()
                if stock_df.empty: continue

                stock_df.reset_index(inplace=True)
                if 'index' in stock_df.columns: stock_df = stock_df.rename(columns={'index': 'Date'})
                stock_df.insert(0, 'number', symbol)
                if isinstance(stock_df.columns, pd.MultiIndex):
                    stock_df.columns = stock_df.columns.get_level_values(0)

                final_cols = ['number', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume']
                stock_df = stock_df[[c for c in final_cols if c in stock_df.columns]]

                self.sql.upload_all(stock_df, table_name)
            except Exception as e:
                logger.error(f"處理 {symbol} 時發生錯誤: {e}")

    async def _update_all_cost_async(self):
        """[Async] 批量更新台股股價"""
        all_stocks = self.fetch_all_tw_stock_list()
        if not all_stocks:
            return

        stats = self.get_stock_stats('stock_cost')
        new_stocks, existing_stocks = [], []
        
        for s_info in all_stocks:
            symbol = f"{s_info['code']}{s_info['suffix']}"
            if symbol not in stats:
                new_stocks.append(symbol)
            else:
                s_stat = stats[symbol]
                days_diff = (datetime.now() - pd.to_datetime(s_stat['first_date'])).days
                if s_stat['row_count'] < 100 and days_diff < 365:
                    new_stocks.append(symbol)
                else:
                    existing_stocks.append(symbol)
        
        logger.info(f"台股分類: 全量 {len(new_stocks)} 支, 增量 {len(existing_stocks)} 支 (併發限制: 5)")

        # 1. 處理全量 (縮小 batch 以防 YF 限速)
        tasks = []
        for i in range(0, len(new_stocks), 3):
            batch = new_stocks[i : i + 3]
            tasks.append(self._fetch_and_upload_task(batch, 'stock_cost', period="max"))
        # 分塊執行 (每 5 個任務一組) 以防同時啟動過多請求
        for chunk_idx in range(0, len(tasks), 5):
            chunk = tasks[chunk_idx : chunk_idx + 5]
            await asyncio.gather(*chunk)

        # 2. 處理增量
        tasks = []
        for i in range(0, len(existing_stocks), 15):
            batch = existing_stocks[i : i + 15]
            min_last = min([pd.to_datetime(stats[s]['last_date']) for s in batch])
            start_param = (min_last + timedelta(days=1)).strftime('%Y-%m-%d')
            if pd.to_datetime(start_param).date() >= date.today():
                continue
            tasks.append(self._fetch_and_upload_task(batch, 'stock_cost', start=start_param))
        # 分塊執行 (每 5 個任務一組) 以防同時啟動過多請求
        for chunk_idx in range(0, len(tasks), 5):
            chunk = tasks[chunk_idx : chunk_idx + 5]
            await asyncio.gather(*chunk)

    async def _update_us_cost_async(self):
        """[Async] 批量更新活躍正規美股股價 (過濾 status='active' 且 asset_type='stock' 並支援 429 熔斷)"""
        query = "SELECT symbol FROM stocks_us WHERE status = 'active' AND asset_type = 'stock'"
        try:
            with self.sql.engine.connect() as conn:
                try:
                    us_symbols = pd.read_sql(text(query), conn)['symbol'].tolist()
                except Exception as col_err:
                    logger.warning(f"讀取篩選欄位失敗，退回全量 stocks_us 查詢: {col_err}")
                    us_symbols = pd.read_sql(text("SELECT symbol FROM stocks_us"), conn)['symbol'].tolist()
            if not us_symbols:
                return

            stats = self.get_stock_stats('stock_cost_us')
            new_stocks, existing_stocks = [], []
            for s in us_symbols:
                if s not in stats:
                    new_stocks.append(s)
                else:
                    s_stat = stats[s]
                    days_diff = (datetime.now() - pd.to_datetime(s_stat['first_date'])).days
                    if s_stat['row_count'] < 100 and days_diff < 365:
                        new_stocks.append(s)
                    else:
                        existing_stocks.append(s)

            logger.info(f"美股分類(active stock): 全量 {len(new_stocks)} 支, 增量 {len(existing_stocks)} 支 (併發限制: 5)")

            tasks_new = []
            for i in range(0, len(new_stocks), 5):
                batch = new_stocks[i:i + 5]
                tasks_new.append(self._fetch_and_upload_task(batch, 'stock_cost_us', period="max"))
            for chunk_idx in range(0, len(tasks_new), 5):
                if self._check_global_cooling():
                    logger.warning("美股全量更新觸發全域 429 熔斷，中止後續全量分塊以保護 IP 配額。")
                    break
                chunk = tasks_new[chunk_idx:chunk_idx + 5]
                await asyncio.gather(*chunk)

            tasks_exist = []
            for i in range(0, len(existing_stocks), 20):
                batch = existing_stocks[i:i + 20]
                min_last = min([pd.to_datetime(stats[s]['last_date']) for s in batch])
                start_param = (min_last + timedelta(days=1)).strftime('%Y-%m-%d')
                if pd.to_datetime(start_param).date() >= date.today():
                    continue
                tasks_exist.append(self._fetch_and_upload_task(batch, 'stock_cost_us', start=start_param))
            for chunk_idx in range(0, len(tasks_exist), 5):
                if self._check_global_cooling():
                    logger.warning("美股增量更新觸發全域 429 熔斷，中止後續增量分塊以保護 IP 配額。")
                    break
                chunk = tasks_exist[chunk_idx:chunk_idx + 5]
                await asyncio.gather(*chunk)
            logger.info("美股價格更新完成")
        except Exception as e:
            logger.error(f"美股更新失敗: {e}")

    async def _fetch_and_upload_task(self, batch, table_name, **kwargs):
        """輔助任務：抓取並上傳"""
        data = await self._fetch_prices_async(batch, **kwargs)
        if not data.empty:
            # upload_all 目前是同步的，在 ThreadPool 執行以防阻塞 EventLoop
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(self._executor, lambda: self._process_and_upload_batch(data, batch, table_name))
            
            # 隨機微小延遲避免連發 (針對全量更新增加等待時間)
            wait_time = random.uniform(2.0, 5.0) if "max" in kwargs.get("period", "") else random.uniform(0.5, 2.0)
            await asyncio.sleep(wait_time)

    def _run_async_task(self, coro):
        """同步環境運行非同步任務的輔助器 (確保使用獨立 EventLoop 避免衝突)"""
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def update_all_cost(self):
        """批量更新台股股價 (同步包裝器)"""
        return self._run_async_task(self._update_all_cost_async())

    def update_us_cost(self):
        """更新美股股價 (同步包裝器)"""
        return self._run_async_task(self._update_us_cost_async())

    def fetch_and_cache_splits(self, ticker: str, force_refresh: bool = False) -> pd.DataFrame:
        """
        從快取或外部 yfinance API 獲取並更新股票分割 (Stock Splits) 資料。
        實施 7 天 TTL 快取失效保護與完整的例外安全防護。
        """
        try:
            safe_ticker = str(ticker).strip().upper()
        except Exception as e:
            logger.error(f"Ticker 標準化錯誤: {e}")
            return pd.DataFrame()

        if not safe_ticker:
            return pd.DataFrame()

        # 1. 檢查快取過期狀態
        try:
            last_updated = self.sql.get_splits_last_updated(safe_ticker)
            if last_updated and not force_refresh:
                ttl = timedelta(days=7)
                now_dt = datetime.now()
                # 確保 datetime 比較時時區相容
                if hasattr(last_updated, 'tzinfo') and last_updated.tzinfo is not None:
                    last_updated = last_updated.tz_localize(None) if hasattr(last_updated, 'tz_localize') else last_updated.replace(tzinfo=None)
                if now_dt - last_updated < ttl:
                    logger.info(f"[{safe_ticker}] 股票分割快取有效 (上次更新: {last_updated.date()})，自 DB 讀取")
                    return self.sql.get_stock_splits(safe_ticker)
        except Exception as e_cache:
            logger.warning(f"檢查 {safe_ticker} 分割快取狀態異常: {e_cache}")

        # 2. 快取失效或強制更新：呼叫 yfinance
        logger.info(f"[{safe_ticker}] 開始自 yfinance 獲取股票分割資料...")
        session_to_use = self.curl_session if self.curl_session is not None else self.http_session

        try:
            t = yf.Ticker(safe_ticker, session=session_to_use)
            splits_series = t.splits

            if splits_series is not None and not splits_series.empty:
                splits_df = pd.DataFrame({
                    'split_date': pd.to_datetime(splits_series.index).strftime('%Y-%m-%d'),
                    'split_ratio': splits_series.values
                })
                self.sql.upsert_stock_splits(safe_ticker, splits_df)
            else:
                logger.info(f"[{safe_ticker}] yfinance 無分割記錄，寫入負快取同步時間戳")
                self.sql.update_sync_log(safe_ticker, 'splits')

            # 重新從 DB 讀取標準格式資料
            return self.sql.get_stock_splits(safe_ticker)

        except Exception as e_yf:
            logger.warning(f"[{safe_ticker}] yfinance 獲取股票分割失敗 (將嘗試讀取 DB 既有資料): {e_yf}")
            try:
                return self.sql.get_stock_splits(safe_ticker)
            except Exception:
                return pd.DataFrame()


if __name__ == "__main__":
    manager = StockCostManager()
    logger.info(">>> 啟動全市場價格更新作業 (非同步併發模式) <<<")
    manager.update_all_cost()
    manager.update_us_cost()
    logger.info(">>> 全市場價格更新作業結束 <<<")