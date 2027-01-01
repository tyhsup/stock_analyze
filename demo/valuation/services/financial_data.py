import pandas as pd
import numpy as np
import logging
import sys
import os
import subprocess
import json
import platform
from sqlalchemy import text
import datetime
import requests
import pickle
import time
from pathlib import Path
from typing import Optional, Dict, Any

# Adapt imports for Django environment
from stock_Django.mySQL_OP import OP_Fun, clean_finite_float, retry_on_deadlock

logger = logging.getLogger(__name__)

# twse-cli 執行檔路徑 (跨平台支援)
_CLI_BASE_DIR = Path(__file__).resolve().parents[3] / "twse-cli-v2" / "bin"
_CLI_EXE = str(_CLI_BASE_DIR / ("twse-cli.exe" if platform.system() == "Windows" else "twse-cli"))
if not Path(_CLI_EXE).exists():
    if platform.system() == "Windows" and Path(r"e:\Infinity\mydjango\twse-cli-v2\bin\twse-cli.exe").exists():
        _CLI_EXE = r"e:\Infinity\mydjango\twse-cli-v2\bin\twse-cli.exe"
    else:
        _CLI_EXE = ""

# In-process 記憶體快取：避免頻繁啟動 CLI 子進程
_TWSE_CLI_CACHE: Dict[str, Dict[str, Any]] = {}
_TWSE_CLI_CACHE_TTL_SECONDS = 3600  # 1 小時

# tpex-cli 執行檔路徑 (跨平台支援)
_TPEX_CLI_BASE_DIR = Path(__file__).resolve().parents[3] / "tpex-cli" / "bin"
_TPEX_CLI_EXE = str(_TPEX_CLI_BASE_DIR / ("tpex-pp-cli.exe" if platform.system() == "Windows" else "tpex-pp-cli"))
if not Path(_TPEX_CLI_EXE).exists():
    if platform.system() == "Windows" and Path(r"e:\Infinity\mydjango\tpex-cli\bin\tpex-pp-cli.exe").exists():
        _TPEX_CLI_EXE = r"e:\Infinity\mydjango\tpex-cli\bin\tpex-pp-cli.exe"
    else:
        _TPEX_CLI_EXE = ""

_TPEX_CLI_CACHE: Dict[str, Dict[str, Any]] = {}
_TPEX_CLI_CACHE_TTL_SECONDS = 3600  # 1 小時

def get_expected_latest_financial_period(market: str, now: Optional[datetime.datetime] = None) -> tuple[int, int]:
    """依據市場（tw/us）與當前月份推算最新應公告之財報年度與季度，採單一真實來源供多模組共用。"""
    ref_now = now or datetime.datetime.now()
    cur_year = ref_now.year
    cur_month = ref_now.month
    market_norm = (market or 'tw').strip().lower()

    if market_norm == 'tw':
        if cur_month >= 12:
            return cur_year, 3
        if cur_month >= 9:
            return cur_year, 2
        if cur_month >= 6:
            return cur_year, 1
        if cur_month >= 4:
            return cur_year - 1, 4
        return cur_year - 1, 3

    if cur_month in (1, 2):
        return cur_year - 1, 3
    if cur_month in (3, 4, 5):
        return cur_year - 1, 4
    if cur_month in (6, 7, 8):
        return cur_year, 1
    if cur_month in (9, 10, 11):
        return cur_year, 2
    return cur_year, 3


class FinancialDataLoader:
    def __init__(self, ticker_symbol, auto_refresh: bool = True):
        self.op = OP_Fun()
        self.raw_data = None
        self.auto_refresh = bool(auto_refresh)
        
        # 判斷市場 (邏輯：包含 .TW 或 純數字 為台灣，否則為美國)
        temp_symbol = ticker_symbol.upper()
        if ".TW" in temp_symbol or ".TWO" in temp_symbol or temp_symbol.isdigit():
            # 台灣市場
            self.market = 'tw'
            self.symbol = temp_symbol.replace(".TWO", "").replace(".TW", "")
            # 定義完整的 yfinance 搜尋代號
            if ".TWO" in temp_symbol:
                self.full_symbol = f"{self.symbol}.TWO"
            elif ".TW" in temp_symbol:
                self.full_symbol = f"{self.symbol}.TW"
            else:
                # 純數字台灣股票：查詢 stocks_tw 中的 market 欄位以判定上市或上櫃
                try:
                    query = "SELECT market FROM stocks_tw WHERE symbol = :symbol"
                    with self.op.engine.connect() as conn:
                        row = conn.execute(text(query), {"symbol": self.symbol}).fetchone()
                        market_type = row[0].strip().lower() if row and row[0] else ""
                    if market_type == "otc":
                        self.full_symbol = f"{self.symbol}.TWO"
                    else:
                        self.full_symbol = f"{self.symbol}.TW"
                except Exception as e:
                    logger.error(f"Error querying stock market type for {self.symbol}: {e}")
                    self.full_symbol = f"{self.symbol}.TW"
        else:
            # 美國市場
            self.market = 'us'
            self.symbol = temp_symbol
            self.full_symbol = temp_symbol
        
        # curl_cffi session for yfinance 1.2.0+ (requests.Session no longer supported)
        from stock_Django.http_security import create_secure_curl_session
        self.yf_session = create_secure_curl_session()
        # requests session 保留給一般 HTTP 請求使用
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
        })
        self.cache_dir = Path(__file__).parent / ".cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.is_etf = self._check_if_etf(ticker_symbol)

    def _check_if_etf(self, ticker_symbol) -> bool:
        """判斷標的是否為 ETF，台股透過本地 stock_table_tw 判斷，美股透過本地快取與 yfinance info 判斷"""
        # 台股判斷邏輯
        if self.market == 'tw':
            try:
                # 查詢本地的 stock_table_tw，看 CFI Code 是否為 CE 開頭
                query = "SELECT COUNT(*) FROM stock_table_tw WHERE `有價證卷代號` = :symbol AND `CFI Code` LIKE 'CE%%'"
                with self.op.engine.connect() as conn:
                    result = conn.execute(text(query), {"symbol": self.symbol}).fetchone()
                    if result and result[0] > 0:
                        logger.info(f"[ETF Detection] Local DB match: {self.symbol} is a TW ETF.")
                        return True
            except Exception as e:
                logger.error(f"Error checking ETF status for TW stock {self.symbol}: {e}")
            
            # 台股保底邏輯：如果代號長度大於等於 4 且以 00 開頭（例如 0050, 00878 等）
            if len(self.symbol) >= 4 and self.symbol.startswith("00"):
                return True
                
            return False

        # 美股判斷邏輯
        else:
            symbol_upper = self.symbol.upper()
            
            # 優先比對常用美股 ETF 清單
            US_ETF_LIST = {
                "SPY", "QQQ", "DIA", "IWM", "VOO", "IVV", "VTI", "SOXX", "SMH", 
                "XLK", "XLF", "XLV", "XLE", "XLY", "XLP", "XLI", "XLB", "XLRE", "XLU"
            }
            if symbol_upper in US_ETF_LIST:
                logger.info(f"[ETF Detection] Static list match: {self.symbol} is a US ETF.")
                return True

            cache_file = self.cache_dir / "security_type_cache.json"
            cache_data = {}
            if cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        cache_data = json.load(f)
                except Exception as e:
                    logger.error(f"Error reading security type cache: {e}")
            
            if symbol_upper in cache_data:
                return cache_data[symbol_upper] == "ETF"
            
            # 快取 miss，優先使用免驗證的 Chart API 取得 instrumentType
            try:
                logger.info(f"[ETF Detection] Cache miss for US symbol {self.symbol}. Fetching from Chart API...")
                chart_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{self.full_symbol}"
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
                }
                from stock_Django.http_security import safe_http_get
                resp = safe_http_get(chart_url, headers=headers, timeout=5)
                is_etf = False
                
                if resp.status_code == 200:
                    data = resp.json()
                    meta = data.get("chart", {}).get("result", [{}])[0].get("meta", {})
                    instrument_type = meta.get("instrumentType", "").upper()
                    is_etf = (instrument_type == "ETF")
                    logger.info(f"[ETF Detection] Chart API response: {self.symbol} is {instrument_type}.")
                else:
                    # Fallback to yfinance if Chart API fails
                    import yfinance as yf
                    ticker = yf.Ticker(self.full_symbol, session=self.yf_session)
                    info = ticker.info
                    quote_type = info.get("quoteType", "EQUITY")
                    is_etf = (quote_type == "ETF")
                    logger.info(f"[ETF Detection] Fallback yfinance response: {self.symbol} is {quote_type}.")
                
                # 寫入快取
                cache_data[symbol_upper] = "ETF" if is_etf else "STOCK"
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(cache_data, f, indent=4)
                
                return is_etf
            except Exception as e:
                logger.error(f"Error querying security type for US symbol {self.symbol}: {e}")
                return False

    def _resolve_us_cik_from_db_or_sec(self) -> Optional[str]:
        """優先查詢本機 stocks_us.cik，若缺失才備援下載 SEC company_tickers.json。"""
        try:
            with self.op.engine.connect() as conn:
                row = conn.execute(
                    text("SELECT cik FROM stocks_us WHERE symbol = :symbol AND cik IS NOT NULL AND cik != '' LIMIT 1"),
                    {"symbol": self.symbol},
                ).fetchone()
                if row and row[0] and not str(row[0]).startswith("<MagicMock"):
                    return str(row[0]).strip().zfill(10)
        except Exception as exc:
            logger.debug(f"Local stocks_us CIK lookup fallback for {self.symbol}: {exc}")

        from stock_Django.scraper_us import get_us_stock_list
        stocks_info = get_us_stock_list()
        row = stocks_info[stocks_info['symbol'] == self.symbol]
        if not row.empty:
            return str(row.iloc[0]['cik']).strip().zfill(10)
        return None

    def ensure_data_freshness_sync(self, max_periods: Optional[int] = None) -> dict:
        """
        檢查資料是否為最新，若非最新則自動抓取更新（同步阻塞）。
        max_periods：若設定（例如背景看盤僅先補最近 2 季），只同步最新的前 N 個缺失季別以避免 30s 截斷。
        """
        if self.is_etf:
            logger.info(f"Skipping financial data update for ETF: {self.symbol}")
            return {"updated": False, "remaining_periods": 0, "scraped_quarters": 0}

        table_name = f"financial_raw_{self.market}"
        query = f"SELECT MAX(year * 10 + quarter) as latest_val, COUNT(DISTINCT year * 10 + quarter) as q_count FROM {table_name} WHERE symbol = :symbol"
        existing_periods = set()
        with self.op.engine.connect() as conn:
            row = conn.execute(text(query), {"symbol": self.symbol}).fetchone()
            latest_db_val = int(row[0]) if row and row[0] and isinstance(row[0], (int, float)) else 0
            q_count = int(row[1]) if row and row[1] and isinstance(row[1], (int, float)) else 0
            if self.market == 'tw' and (latest_db_val == 0 or q_count < 4 or max_periods is not None):
                try:
                    p_rows = conn.execute(
                        text(f"SELECT DISTINCT year, quarter FROM {table_name} WHERE symbol = :symbol"),
                        {"symbol": self.symbol},
                    ).fetchall()
                    existing_periods = {
                        (int(r[0]), int(r[1]))
                        for r in p_rows
                        if r and len(r) >= 2 and isinstance(r[0], (int, float)) and isinstance(r[1], (int, float))
                    }
                except Exception:
                    existing_periods = set()

        now = datetime.datetime.now()
        cur_year = now.year
        cur_month = now.month
        # 1 至 3 月跨年期間額外往前推 1 年，確保保留完整 5 年以上歷史視窗
        history_start_year = cur_year - (6 if cur_month < 4 else 5)
        target_year, target_q = get_expected_latest_financial_period(self.market, now)
        target_val = target_year * 10 + target_q

        if latest_db_val < target_val or q_count < 4:
            logger.info(f"Data for {self.symbol} ({self.market}) is stale or incomplete (Latest: {latest_db_val}, Count: {q_count}, Target: {target_val}). Updating...")
            try:
                if self.market == 'us':
                    from stock_Django.scraper_us import scrape_us_financials
                    cik = self._resolve_us_cik_from_db_or_sec()
                    if cik:
                        df = scrape_us_financials(self.symbol, cik)
                        if not df.empty:
                            df_filtered = df[df['year'] >= history_start_year]
                            self.op.bulk_upsert_raw_financials(df_filtered, market='us')
                            return {"updated": True, "remaining_periods": 0, "scraped_quarters": int(df_filtered[['year', 'quarter']].drop_duplicates().shape[0])}
                    return {"updated": False, "remaining_periods": 0, "scraped_quarters": 0}
                else:
                    from stock_Django.scraper_tw_pw import scrape_tw_financials_playwright, scrape_tw_financials_multi
                    all_target_periods = [
                        (y, q)
                        for y in range(history_start_year, cur_year + 1)
                        for q in range(1, 5)
                        if (y * 10 + q) <= target_val
                    ]
                    missing_periods = [p for p in all_target_periods if p not in existing_periods]
                    if not missing_periods:
                        missing_periods = [(target_year, target_q)]

                    if latest_db_val == 0 or q_count < 4 or len(missing_periods) > 1:
                        # 限縮至最新 12 季，並於指定 max_periods 時優先抓取最新缺漏季別以免逾時截斷
                        candidate_periods = missing_periods[-12:]
                        if max_periods is not None and max_periods > 0:
                            selected_periods = candidate_periods[-int(max_periods):]
                            remaining = max(0, len(candidate_periods) - len(selected_periods))
                        else:
                            selected_periods = candidate_periods
                            remaining = 0

                        logger.info(f"Incomplete TW stock data detected: {self.symbol} (Count: {q_count}, Target batch: {len(selected_periods)}, Remaining: {remaining}). Fetching history...")
                        if len(selected_periods) == 1:
                            df = scrape_tw_financials_playwright(self.symbol, selected_periods[0][0], selected_periods[0][1])
                        else:
                            df = scrape_tw_financials_multi(self.symbol, selected_periods)
                    else:
                        remaining = 0
                        selected_periods = [(target_year, target_q)]
                        df = scrape_tw_financials_playwright(self.symbol, target_year, target_q)

                    if not df.empty:
                        self.op.bulk_upsert_raw_financials(df, market='tw')
                        return {"updated": True, "remaining_periods": remaining, "scraped_quarters": len(selected_periods)}
                    return {"updated": False, "remaining_periods": remaining, "scraped_quarters": 0}
            except Exception as e:
                logger.error(f"Failed to auto-update {self.symbol}: {e}")
                return {"updated": False, "remaining_periods": 0, "scraped_quarters": 0}

        return {"updated": False, "remaining_periods": 0, "scraped_quarters": 0}

    def ensure_data_freshness(self):
        """檢查資料是否為最新，若非最新則在背景非同步啟動更新"""
        if not getattr(self, "auto_refresh", True) or self.is_etf:
            if self.is_etf:
                logger.info(f"Skipping financial data update for ETF: {self.symbol}")
            return
        table_name = f"financial_raw_{self.market}"
        query = f"SELECT MAX(year * 10 + quarter) as latest_val, COUNT(DISTINCT year * 10 + quarter) as q_count FROM {table_name} WHERE symbol = :symbol"
        with self.op.engine.connect() as conn:
            row = conn.execute(text(query), {"symbol": self.symbol}).fetchone()
            latest_db_val = int(row[0]) if row and row[0] and isinstance(row[0], (int, float)) else 0
            q_count = int(row[1]) if row and row[1] and isinstance(row[1], (int, float)) else 0

        target_year, target_q = get_expected_latest_financial_period(self.market)
        target_val = target_year * 10 + target_q

        if latest_db_val < target_val or q_count < 4:
            logger.info(f"[Freshness] Financial data for {self.symbol} is stale/incomplete. Triggering background refresh.")
            from stock_Django.data_freshness import trigger_refresh_if_stale
            is_tw = self.market == 'tw'
            trigger_refresh_if_stale(self.full_symbol, is_tw, self.op.engine)

    def _load_us_xbrl_supplement(self) -> pd.DataFrame:
        """從 sec_financial_xbrl 載入標準化美股年/季報作為 financial_raw_us 之非破壞式補充層。"""
        XBRL_CONCEPT_ALIASES = {
            "Revenue": "Revenues",
            "NetIncome": "NetIncomeLoss",
            "PretaxIncomeLoss": "IncomeBeforeIncomeTaxes",
            "IncomeTaxes": "IncomeTaxExpenseBenefit",
            "CashAndCashEquivalents": "CashAndCashEquivalentsAtCarryingValue",
            "DepreciationExpense": "DepreciationAndAmortization",
            "SharesAverage": "WeightedAverageNumberOfSharesOutstandingBasic",
            "SharesFullyDilutedAverage": "WeightedAverageNumberOfSharesDiluted",
        }
        try:
            with self.op.engine.connect() as conn:
                rows = conn.execute(
                    text("""
                        SELECT fiscal_year, fiscal_quarter, concept, value
                        FROM sec_financial_xbrl
                        WHERE UPPER(ticker) = :symbol
                        ORDER BY fiscal_year ASC, fiscal_quarter ASC
                    """),
                    {"symbol": self.symbol},
                ).fetchall()
        except Exception as exc:
            logger.debug(f"SecFinancialXbrl supplement skipped for {self.symbol}: {exc}")
            return pd.DataFrame()

        if not rows:
            return pd.DataFrame()

        records = []
        for r in rows:
            if not r or len(r) < 4:
                continue
            fy_raw, fq_raw, concept_raw, val_raw = r[0], r[1], r[2], r[3]
            if not isinstance(fy_raw, (int, float)) or not isinstance(fq_raw, (int, float)):
                continue
            val = clean_finite_float(val_raw, round_digits=4)
            if val is None:
                continue
            fy = int(fy_raw)
            fq = 4 if int(fq_raw) == 0 else int(fq_raw)
            concept = str(concept_raw or "").strip()
            if not concept:
                continue
            date_label = f"{fy}Q{fq}"
            records.append({"date": date_label, "item_name": concept, "amount": val})
            alias = XBRL_CONCEPT_ALIASES.get(concept)
            if alias:
                records.append({"date": date_label, "item_name": alias, "amount": val})

        if not records:
            return pd.DataFrame()

        df_x = pd.DataFrame(records)
        pivoted = df_x.pivot_table(index="date", columns="item_name", values="amount", aggfunc="first")
        return pivoted.sort_index()

    def get_full_financials(self):
        """從 MySQL 讀取原始數據並轉換為 DataFrame 格式 (加入實例級快取)"""
        if hasattr(self, '_cached_financials'):
            return self._cached_financials

        if self.is_etf:
            empty_res = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
            self._cached_financials = empty_res
            return empty_res

        self.ensure_data_freshness()

        table_name = f"financial_raw_{self.market}"
        query = f"SELECT year, quarter, statement_type, item_name, amount FROM {table_name} WHERE symbol = :symbol ORDER BY year DESC, quarter DESC"

        with self.op.engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params={"symbol": self.symbol})

        # 轉換為 DCF 需要的格式 (橫表)
        if self.market == 'us':
            pivoted_all = pd.DataFrame()
            if not df.empty:
                logger.info(f"Successfully loaded {len(df)} financial items from local MySQL for {self.symbol}")
                self.raw_data = df
                df['date'] = df['year'].astype(str) + "Q" + df['quarter'].astype(str)
                pivoted_all = df.pivot_table(index='date', columns='item_name', values='amount', aggfunc='first').sort_index()

            # 以標準化 SecFinancialXbrl 非破壞式補齊缺失概念或空庫標的
            xbrl_pivoted = self._load_us_xbrl_supplement()
            if not xbrl_pivoted.empty:
                if pivoted_all.empty:
                    pivoted_all = xbrl_pivoted
                    logger.info(f"Loaded US standardized XBRL fallback from sec_financial_xbrl for {self.symbol}")
                else:
                    pivoted_all = pivoted_all.combine_first(xbrl_pivoted).sort_index()

            if pivoted_all.empty:
                logger.error(f"No financial data found in local MySQL for {self.symbol}. Please run the scraper first.")
                empty_res = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
                self._cached_financials = empty_res
                return empty_res

            res = (pivoted_all, pivoted_all, pivoted_all)
            self._cached_financials = res
            return res

        if df.empty:
            logger.error(f"No financial data found in local MySQL for {self.symbol}. Please run the scraper first.")
            empty_res = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
            self._cached_financials = empty_res
            return empty_res

        logger.info(f"Successfully loaded {len(df)} financial items from local MySQL for {self.symbol}")

        # 統一單位：台股資料在 MOPS 是「千元」，美股 SEC 通常是「元」
        # 我們統一轉換為「元」(Absolute Units)
        if self.market == 'tw':
            df['amount'] = df['amount'] * 1000

        self.raw_data = df

        dfs = {}
        for st in ['IS', 'BS', 'CF']:
            st_df = df[df['statement_type'] == st].copy()
            if not st_df.empty:
                st_df['date'] = st_df['year'].astype(str) + "Q" + st_df['quarter'].astype(str)
                pivoted = st_df.pivot_table(index='date', columns='item_name', values='amount', aggfunc='first')
                dfs[st] = pivoted.sort_index()
            else:
                dfs[st] = pd.DataFrame()

        res = (dfs.get('IS'), dfs.get('BS'), dfs.get('CF'))
        self._cached_financials = res
        return res

    def _get_financials_from_yfinance(self):
        """
        Fallback: fetch financial statements directly from yfinance when DB is empty.
        Returns (is_df, bs_df, cf_df) in the same pivoted format as get_full_financials.
        """
        # Try cache first
        cached = self._load_from_cache('financials')
        if cached:
            return cached['is'], cached['bs'], cached['cf']
            
        try:
            ticker = yf.Ticker(self.full_symbol, session=self.yf_session)
            
            # Fetch annual financials (more stable than quarterly for DCF)
            income_stmt = ticker.financials       # Annual income statement
            balance_sheet = ticker.balance_sheet  # Annual balance sheet
            cash_flow = ticker.cashflow           # Annual cash flow
            
            def transpose_and_rename(df):
                """Transpose yfinance df (items as rows, dates as cols) to (dates as rows, items as cols)"""
                if df is None or df.empty:
                    return pd.DataFrame()
                df_t = df.T.copy()
                # Convert column index to string year labels
                df_t.index = [str(d.year) + "Q4" for d in df_t.index]
                df_t.index.name = 'date'
                return df_t
            
            is_df = transpose_and_rename(income_stmt)
            bs_df = transpose_and_rename(balance_sheet)
            cf_df = transpose_and_rename(cash_flow)
            
            if is_df.empty and bs_df.empty:
                logger.error(f"yfinance returned no financial data for {self.full_symbol}")
                return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            
            logger.info(f"Successfully loaded financial data from yfinance for {self.full_symbol}")
            
            # Save to cache
            self._save_to_cache({'is': is_df, 'bs': bs_df, 'cf': cf_df}, 'financials')
            
            return is_df, bs_df, cf_df
            
        except Exception as e:
            logger.error(f"yfinance financial data fallback failed for {self.full_symbol}: {e}")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    def _save_to_cache(self, data, data_type):
        try:
            with open(self.cache_dir / f"{self.full_symbol}_{data_type}.pkl", 'wb') as f:
                pickle.dump({'data': data, 'timestamp': time.time()}, f)
        except: pass

    def _load_from_cache(self, data_type, max_age_hours=24):
        path = self.cache_dir / f"{self.full_symbol}_{data_type}.pkl"
        if not path.exists(): return None
        try:
            with open(path, 'rb') as f:
                cached = pickle.load(f)
            return cached['data'] if (time.time() - cached['timestamp'])/3600 < max_age_hours else None
        except: return None

    def extract_projection_start(self):
        is_df, bs_df, _ = self.get_full_financials()
        if is_df.empty or bs_df.empty: return None
        
        # 計算 TTM (最近四季累計) 對於損益表項目
        # 如果不足 4 季，則進行年化 (例如 2 季 * 2)
        recent_is = is_df.iloc[-4:]
        num_q = len(recent_is)
        multiplier = 4.0 / num_q if num_q > 0 else 4.0
        
        def get_ttm(df: pd.DataFrame, keys: list) -> float:
            if df.empty: return 0.0
            # 重要修正：美股或台股有多個可選標籤時，採取「優先順序填補」，而非全部加總
            # 避免同時加總了 Revenues 和 TotalRevenue 導致數值翻倍
            combined = pd.Series(np.nan, index=df.index)
            for k in keys:
                if k in df.columns:
                    # 使用 fillna 確保優先順序：前面的 key 優先
                    combined = combined.fillna(df[k])
            
            quarterly_sum = combined.fillna(0)
            if quarterly_sum.empty: return 0.0
            
            # 關鍵修正：台美股 Q4 或年報項目可能是全年度加總（如 MOPS Q4 損益表或 COST 10-K）
            # 若最近四期中存在顯著年報總計（> 其餘 3 期平均 2.5 倍），直接採用該全年度數據避免重複累加
            if len(quarterly_sum) >= 4:
                last_4 = quarterly_sum.iloc[-4:]
                abs_last_4 = last_4.abs()
                max_iloc = int(abs_last_4.to_numpy().argmax())
                max_abs = float(abs_last_4.iloc[max_iloc])
                mean_others = float((abs_last_4.sum() - max_abs) / 3.0)
                if mean_others > 0 and max_abs > 2.5 * mean_others:
                    return float(last_4.iloc[max_iloc])
            
            # 判讀是否為年報 (資料間隔約 365 天)
            is_annual = False
            if len(df) >= 2:
                try:
                    # 使用 pandas 的 diff 計算日期差異
                    # 注意：df.index 在此處通常是 YYYYQX 格式字串，轉換為 Datetime 判斷間隔
                    dates = pd.to_datetime([str(i).replace('Q1','-03-31').replace('Q2','-06-30').replace('Q3','-09-30').replace('Q4','-12-31') for i in df.index], errors='coerce')
                    intervals = dates.to_series().diff().dt.days.dropna()
                    if not intervals.empty and intervals.mean() > 300:
                        is_annual = True
                except:
                    # Fallback check
                    is_annual = all(len(str(idx)) == 4 or str(idx).endswith('Q4') for idx in df.index)
            
            if is_annual:
                # 若為年報，取最新一期即代表年度數據
                val = quarterly_sum.iloc[-1]
            else:
                # 若為季報，則加總最近四期 (即 TTM)
                val = quarterly_sum.iloc[-4:].sum()
            
            # 關鍵修正：對於美股，SEC 資料單位通常是 Absolute (1) 或 Millions (1,000,000)
            # 如果數值異常小 (例如營收 < 100 萬且市場是美股)，可能是單位問題
            if self.market == 'us' and val < 1e7: # 假設營收都大於 1000 萬美金
                 # Check if the DB table has very small numbers which implies Million units
                 val *= 1_000_000
            return val

        # 資產負債表取最近一期 (Point in Time)
        last_bs = bs_df.iloc[-1]

        # 定義映射對照表 (包含中文 MOPS 欄位名稱 和 英文 yfinance 欄位名稱)
        mapping = {
            'tw': {
                # yfinance 英文欄位名稱 (fallback) + MOPS 中文欄位名稱 (DB)
                'revenue': ["Total Revenue", "Revenue", "Operating Revenue", "營業收入合計", "營業收入", "營業收入淨額", "Net Sales", "運輸收入"],
                'ebit': ["Operating Income", "EBIT", "Operating Income Loss", "營業利益（損失）", "營業利益", "營業利益淨額", "Operating Profit", "運輸利益"],
                'pretax_income': ["稅前淨利", "稅前淨利（淨損）", "繼續營業單位稅前淨利（淨損）", "繼續營業單位稅前淨利（負擔）", "Pretax Income", "Income Before Tax"],
                'tax_expense': ["所得稅費用", "所得稅費用（利益）", "所得稅", "所得稅（費用）利益", "Income Tax Expense", "Tax Provision"],
                'diluted_eps': ["稀釋每股盈餘", "Diluted EPS", "基本每股盈餘"],
                'net_income': ["Net Income", "Net Income Common Stockholders", "本期淨利（負擔）", "本期淨利", "歸屬於母公司業主之本期淨利（損）", "本期淨利（淨損）", "Net Profit"],
                'cash': ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "現金及約約資金", "現金及約當現金", "現金", "約當現金", "流動資產-現金及約當現金"],
                'accounts_receivable': ["Accounts Receivable", "Net Receivables", "應收帳款淨額", "應收帳款", "應收票據及帳款", "流動應收帳款", "應收帳款及票據"],
                'inventory': ["Inventory", "存貨", "存貨淨額", "流動資產-存貨"],
                'accounts_payable': ["Accounts Payable", "應付帳款", "應付票據及帳款", "流動應付帳款", "應付帳款及票據"],
                'net_ppe': ["Net PPE", "Property Plant And Equipment Net", "不動產、廠房及設備", "固定資產", "非流動資產-不動產、廠房及設備"],
                'total_debt': ["Total Debt", "Long Term Debt", "Short Long Term Debt", "短期借款", "應付短期票券", "一年內到期長期負債", "長期借款", "應付公司債", "流動/非流動負債-借款", "非流動負債-借款"],
                'operating_lease_liability': ["租賃負債-流動", "租賃負債-非流動", "流動租賃負債", "非流動租賃負債", "租賃負債", "Operating Lease Liability", "Lease Liabilities"],
                'preferred_stock': ["特別股股本", "特別股", "Preferred Stock"],
                'minority_interest': ["非控制權益", "少數股權", "Minority Interest", "非控制權益（淨利）"],
                'pension_deficit': ["淨確定福利負債-非流動", "淨確定福利負債", "應計退休金負債", "Defined Benefit Obligation"],
                'share_capital': ["Common Stock", "Common Stock Equity", "股本", "普通股股本", "歸屬於母公司業主之權益總計", "權益總計"],
                'equity': ["歸屬於母公司業主之權益合計", "權益總額", "歸屬於母公司業主之權益總計", "權益總計", "股東權益合計", "股東權益總計", "Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"],
                'retained_earnings': ["Retained Earnings", "保留盈餘", "累積盈餘"],
                'da': ["Reconciled Depreciation", "Depreciation And Amortization", "Depreciation Amortization Depletion", "折舊及攤銷", "折舊及攤銷費用", "折舊費用", "攤銷費用", "折舊", "攤銷", "折舊及攤銷合計", "折舊及攤銷金額", "折舊、折耗及攤銷"],
                'capex': ["Capital Expenditure", "Capital Expenditures", "取得不動產、廠房及設備", "取得不動產、廠房及設備（不含租賃資產）", "取得資產及設備", "取得不動產、廠房及設備之支出"]
            },
            'us': {
                'revenue': ["Revenues", "RevenueFromContractWithCustomerExcludingCostReportedOnNetBasis", "TotalRevenue", "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax", "TotalRevenues"],
                'ebit': ["OperatingIncomeLoss", "OperatingIncome", "EBIT"],
                'pretax_income': ["IncomeBeforeIncomeTaxes", "IncomeBeforeTax", "PretaxIncome", "ProfitLossBeforeTax"],
                'tax_expense': ["IncomeTaxExpenseBenefit", "IncomeTaxExpense", "TaxProvision"],
                'diluted_eps': ["EarningsPerShareDiluted", "DilutedEPS"],
                'net_income': ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
                'cash': ["CashAndCashEquivalentsAtCarryingValue", "CashAndCashEquivalents", "Cash", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
                'accounts_receivable': ["AccountsReceivableNetCurrent", "AccountsReceivableNet", "ReceivablesNetCurrent"],
                'inventory': ["InventoryNet", "InventoryNetCurrent", "Inventory"],
                'accounts_payable': ["AccountsPayableCurrent", "AccountsPayable"],
                'net_ppe': ["PropertyPlantAndEquipmentNet", "PropertyPlantAndEquipmentNetNoncurrent", "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"],
                'total_debt': ["ShortTermBorrowings", "LongTermDebtCurrent", "LongTermDebtNoncurrent", "LongTermDebt", "CommercialPaper", "LongTermDebtAndCapitalLeaseObligations"],
                'operating_lease_liability': ["OperatingLeaseLiabilityCurrent", "OperatingLeaseLiabilityNoncurrent", "OperatingLeaseLiability", "FinanceLeaseLiabilityCurrent", "FinanceLeaseLiabilityNoncurrent"],
                'preferred_stock': ["PreferredStockValue", "PreferredStockValueOutstanding", "PreferredStockIncludingAdditionalPaidInCapitalNetOfDiscount"],
                'minority_interest': ["MinorityInterest", "MinorityInterestInConsolidatedEntities", "NoncontrollingInterestInConsolidatedEntity"],
                'pension_deficit': ["PensionAndOtherPostretirementDefinedBenefitPlansCurrentLiabilities", "PensionAndOtherPostretirementDefinedBenefitPlansNoncurrentLiabilities", "PensionObligations"],
                'share_capital': ["StockholdersEquity", "CommonStockValue", "AdditionalPaidInCapital", "CommonStockIncludingAdditionalPaidInCapital", "CommonStocksIncludingAdditionalPaidInCapital"], 
                'equity': ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquityAttributableToParent", "CommonStockholdersEquity", "TotalStockholderEquity", "Total Stockholder Equity"],
                'retained_earnings': ["RetainedEarningsAccumulatedDeficit", "RetainedEarnings"],
                'da': ["DepreciationAndAmortization", "DepreciationDepletionAndAmortization", "Depreciation", "AmortizationOfIntangibleAssets", "DepreciationAmortizationAndAccretionNet"],
                'capex': ["CapitalExpenditure", "CapitalExpenditures", "PaymentsToAcquirePropertyPlantAndEquipment", "AcquisitionOfProductiveAssets"]
            }
        }
        
        m = mapping.get(self.market, {})
        
        def get_v_bs(series, keys, label=None):
            for k in keys:
                if k in series and not pd.isna(series[k]):
                    return series[k]
            return 0

        try:
            is_df, bs_df, cf_df = self.get_full_financials()
            if is_df is None or bs_df is None or is_df.empty or bs_df.empty:
                logger.warning(f"Insufficient financial data for {self.symbol} ({self.market})")
                return {}
            
            recent_is = is_df.iloc[-4:] if not is_df.empty else pd.DataFrame()
            recent_cf = cf_df.iloc[-4:] if not cf_df.empty else pd.DataFrame()
            last_bs = bs_df.iloc[-1] if not bs_df.empty else pd.Series()
            
            ebit_ttm = get_ttm(recent_is, m.get('ebit', []))
            # D&A prefers CF if available
            da_ttm = get_ttm(recent_cf, m.get('da', []))
            if da_ttm <= 0:
                da_ttm = get_ttm(recent_is, m.get('da', []))
            
            # TSM 推估: 取得 diluted_eps
            net_income_ttm = get_ttm(recent_is, m.get('net_income', []))
            diluted_eps_ttm = get_ttm(recent_is, m.get('diluted_eps', [])) # if recent_is is 4 quarters, EPS sum is roughly annual EPS
            
            # 如果是台股，eps 從千元還原 (因為在 get_full_financials() 中全部被乘了 1000)
            if self.market == 'tw' and diluted_eps_ttm > 0:
                diluted_eps_ttm = diluted_eps_ttm / 1000
                
            basic_shares = self._get_shares_outstanding()
            diluted_shares = basic_shares
            if diluted_eps_ttm > 0 and net_income_ttm > 0:
                # 反推股數
                implied_diluted = net_income_ttm / diluted_eps_ttm
                if implied_diluted > basic_shares * 0.5 and implied_diluted < basic_shares * 2:
                    diluted_shares = max(implied_diluted, basic_shares)
            
            return {
                'revenue': get_ttm(recent_is, m.get('revenue', [])),
                'ebit': ebit_ttm,
                'ebitda': ebit_ttm + da_ttm,
                'net_income': net_income_ttm,
                'cash': get_v_bs(last_bs, m.get('cash', []), 'cash'),
                'accounts_receivable': get_v_bs(last_bs, m.get('accounts_receivable', []), 'accounts_receivable'),
                'inventory': get_v_bs(last_bs, m.get('inventory', []), 'inventory'),
                'accounts_payable': get_v_bs(last_bs, m.get('accounts_payable', []), 'accounts_payable'),
                'net_ppe': get_v_bs(last_bs, m.get('net_ppe', []), 'net_ppe'),
                'total_debt': get_v_bs(last_bs, m.get('total_debt', []), 'total_debt'),
                'operating_lease_liability': get_v_bs(last_bs, m.get('operating_lease_liability', []), 'operating_lease_liability'),
                'preferred_stock': get_v_bs(last_bs, m.get('preferred_stock', []), 'preferred_stock'),
                'minority_interest': get_v_bs(last_bs, m.get('minority_interest', []), 'minority_interest'),
                'pension_deficit': get_v_bs(last_bs, m.get('pension_deficit', []), 'pension_deficit'),
                'share_capital': get_v_bs(last_bs, m.get('share_capital', []), 'share_capital'),
                'equity': get_v_bs(last_bs, m.get('equity', []), 'equity'),
                'bvps': (get_v_bs(last_bs, m.get('equity', []), 'equity') / basic_shares) if basic_shares > 0 else 0.0,
                'retained_earnings': get_v_bs(last_bs, m.get('retained_earnings', []), 'retained_earnings'),
                'shares_outstanding': basic_shares,
                'diluted_shares': diluted_shares,
                'capex': abs(get_ttm(recent_cf, m.get('capex', []))),
                'depreciation': abs(da_ttm)
            }
        except Exception as e:
            logger.error(f"Mapping Error: {e}")
            return None

    def calculate_historical_ratios(self):
        is_df, bs_df, cf_df = self.get_full_financials()
        if is_df is None or is_df.empty: return {
            'tax_rate': 0.20, 'ebit_margin': 0.15, 
            'capex_as_pct_revenue': 0.05, 'da_as_pct_revenue': 0.05,
            'ar_as_pct_revenue': 0.1, 'inv_as_pct_revenue': 0.1, 'ap_as_pct_revenue': 0.05
        }
        
        # 使用完整的 mapping 查找
        m = self._get_full_mapping()
        
        recent_is = is_df.iloc[-4:] # 取最近 4 季 (年化基準)
        recent_cf = cf_df.iloc[-4:] if not cf_df.empty else pd.DataFrame()
        last_bs = bs_df.iloc[-1]
        
        def get_sum(df, keys):
            if df.empty: return pd.Series([0]*1, index=[0])
            cols = [k for k in keys if k in df.columns]
            return df[cols].sum(axis=1) if cols else pd.Series([0]*len(df), index=df.index)

        rev_series = get_sum(recent_is, m.get('revenue', []))
        ebit_series = get_sum(recent_is, m.get('ebit', []))
        pretax_series = get_sum(recent_is, m.get('pretax_income', []))
        tax_series = get_sum(recent_is, m.get('tax_expense', []))
        
        # D&A 優先從 CF 抓取，否則從 IS 抓取
        da_series = get_sum(recent_cf, m.get('da', []))
        if da_series.sum() <= 0:
            da_series = get_sum(recent_is, m.get('da', []))
        
        capex_series = get_sum(recent_cf, m.get('capex', []))
        
        total_rev = rev_series.sum()
        if total_rev <= 0:
            return {
                'tax_rate': 0.20, 'ebit_margin': 0.15, 
                'capex_as_pct_revenue': 0.05, 'da_as_pct_revenue': 0.05,
                'ar_as_pct_revenue': 0.1, 'inv_as_pct_revenue': 0.1, 'ap_as_pct_revenue': 0.05
            }

        pretax_total = pretax_series.sum()
        tax_total = tax_series.sum()
        
        if pretax_total > 0 and tax_total > 0:
            calc_tax_rate = tax_total / pretax_total
        elif pretax_total < 0 and tax_total < 0:
            calc_tax_rate = tax_total / pretax_total
        else:
            calc_tax_rate = 0.20 # Fallback
            
        calc_tax_rate = max(min(float(calc_tax_rate), 0.5), 0.0)

        # 核心利潤率與支出率 (基於合計以平滑季度變動)
        ebit_margin = ebit_series.sum() / total_rev
        da_ratio = da_series.sum() / total_rev
        # CapEx 在現金流量表通常是負值，取絕對值
        # 關鍵修正：對於資本支出極大的股票，不應直接採納單季/單年的極端值，限制在營收的 50% 以內
        capex_ratio = abs(capex_series.sum()) / total_rev
        
        # 防止異常值 - 針對不同行業調整範圍 (如台積電折舊非常大)
        ebit_margin = max(min(float(ebit_margin), 0.7), -0.1) # 限制獲利率在合理區間
        da_ratio = max(min(float(da_ratio), 0.5), 0.01) 
        capex_ratio = max(min(float(capex_ratio), 0.6), 0.01) # 限制資本支出比例上限
        
        # 營運資本比率 (基於最新推算年化營收)
        # 偵測是年報還是季報：如果最近一期的 index 都是 Q4，視為年報
        last_rev = rev_series.iloc[-1]
        is_annual = all(str(idx).endswith('Q4') for idx in recent_is.index)
        last_rev_annual = last_rev if is_annual else (last_rev * 4)
        
        def get_bs_val(series, keys):
            for k in keys:
                if k in series.index and not pd.isna(series[k]):
                    return series[k]
            return 0

        ar = get_bs_val(last_bs, m.get('accounts_receivable', []))
        inv = get_bs_val(last_bs, m.get('inventory', []))
        ap = get_bs_val(last_bs, m.get('accounts_payable', []))
        
        return {
            'tax_rate': calc_tax_rate,
            'ebit_margin': ebit_margin,
            'da_as_pct_revenue': da_ratio,
            'capex_as_pct_revenue': capex_ratio,
            'ar_as_pct_revenue': ar / last_rev_annual if last_rev_annual > 0 else 0.1,
            'inv_as_pct_revenue': inv / last_rev_annual if last_rev_annual > 0 else 0.1,
            'ap_as_pct_revenue': ap / last_rev_annual if last_rev_annual > 0 else 0.05
        }

    def _get_full_mapping(self):
        """Helper to get the mapping without repeating code"""
        # (This is a simplified version of the mapping in extract_projection_start)
        # Ideally, this should be a class-level constant, but let's keep it simple for now.
        return {
            'tw': {
                'revenue': ["Total Revenue", "Operating Revenue", "營業收入合計", "營業收入", "營業收入淨額"],
                'ebit': ["Operating Income", "EBIT", "營業利益（損失）", "營業利益", "營業利益淨額"],
                'pretax_income': ["稅前淨利", "稅前淨利（淨損）", "繼續營業單位稅前淨利（淨損）", "繼續營業單位稅前淨利（負擔）", "Pretax Income", "Income Before Tax"],
                'tax_expense': ["所得稅費用", "所得稅費用（利益）", "所得稅", "所得稅（費用）利益", "Income Tax Expense", "Tax Provision"],
                'da': ["Depreciation And Amortization", "折舊及攤銷", "折舊及攤銷費用", "折舊費用", "攤銷費用", "折舊", "攤銷", "折舊及攤銷合計"],
                'capex': ["Capital Expenditure", "Capital Expenditures", "取得不動產、廠房及設備", "取得資產及設備"],
                'accounts_receivable': ["Accounts Receivable", "應收帳款淨額", "應收帳款"],
                'inventory': ["Inventory", "存貨", "存貨淨額"],
                'accounts_payable': ["Accounts Payable", "應付帳款"]
            },
            'us': {
                'revenue': ["Revenues", "TotalRevenue", "SalesRevenueNet"],
                'ebit': ["OperatingIncomeLoss"],
                'pretax_income': ["IncomeBeforeIncomeTaxes", "IncomeBeforeTax", "PretaxIncome", "ProfitLossBeforeTax"],
                'tax_expense': ["IncomeTaxExpenseBenefit", "IncomeTaxExpense", "TaxProvision"],
                'da': ["DepreciationAndAmortization", "Depreciation"],
                'capex': ["CapitalExpenditure", "CapitalExpenditures"],
                'accounts_receivable': ["AccountsReceivableNetCurrent"],
                'inventory': ["InventoryNetCurrent"],
                'accounts_payable': ["AccountsPayableCurrent"]
            }
        }.get(self.market, {})

    def get_historical_growth_rates(self):
        is_df, _, _ = self.get_full_financials()
        if is_df is None or is_df.empty: return pd.Series([0.05])
        
        m_rev = {
            'tw': ["營業收入合計", "營業收入"],
            'us': ["Revenues", "TotalRevenue", "RevenueFromContractWithCustomerExcludingCostReportedOnNetBasis", "SalesRevenueNet"]
        }.get(self.market, [])
        
        cols = [k for k in m_rev if k in is_df.columns]
        if not cols: return pd.Series([0.05])
        
        # 獲取營收並排序
        rev = is_df[cols].sum(axis=1).sort_index()
        
        # 關鍵修正：移除 0 或負值，避免 inf
        rev = rev[rev > 0]
        if rev.empty: return pd.Series([0.05])

        # 如果只有兩筆且時間間隔過大，需要年化
        if len(rev) == 2:
            # 解析日期，例如 2023Q3 vs 2025Q3
            d1 = rev.index[0]
            d2 = rev.index[1]
            try:
                q1 = int(d1[:4]) * 4 + int(d1[-1])
                q2 = int(d2[:4]) * 4 + int(d2[-1])
                num_quarters = q2 - q1
                if num_quarters > 0:
                    total_growth = rev.iloc[1] / rev.iloc[0]
                    # 年化成長率：(total_growth ^ (4 / num_quarters)) - 1
                    annual_growth = (total_growth ** (4 / num_quarters)) - 1
                    # 限制在合理範圍 [-50%, +100%]
                    annual_growth = max(min(annual_growth, 1.0), -0.5)
                    return pd.Series([annual_growth])
            except: pass

        if len(rev) >= 4:
            growth = rev.pct_change(4).dropna()
        else:
            growth = rev.pct_change().dropna()
            
        # 清洗 growth：移除 inf 並限制範圍
        import numpy as np
        growth = growth.replace([np.inf, -np.inf], np.nan).dropna()
        # 限制在合理範圍 [-50%, +200%]，防止極端值毀掉模型
        growth = growth.clip(lower=-0.5, upper=2.0)

        return growth if not growth.empty else pd.Series([0.05])

    def _get_shares_outstanding(self):
        """估計發行股數 (絕對單位)"""
        table_name = f"financial_raw_{self.market}"
        
        if self.market == 'tw':
            query = f"SELECT item_name, amount FROM {table_name} WHERE symbol = :symbol AND statement_type = 'BS' AND (item_name LIKE '%%股本%%' OR item_name LIKE '%%CommonStock%%') ORDER BY year DESC, quarter DESC LIMIT 10"
        else:
            # 美股優先找 SharesOutstanding 或 WeightedAverage
            query = f"SELECT item_name, amount FROM {table_name} WHERE symbol = :symbol AND (item_name LIKE '%%CommonStockSharesOutstanding%%' OR item_name LIKE '%%WeightedAverageNumberOfSharesOutstandingBasic%%') ORDER BY year DESC, quarter DESC LIMIT 5"

        with self.op.engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params={"symbol": self.symbol})
            
        if not df.empty:
            if self.market == 'tw':
                for _, row in df.iterrows():
                    if any(x in row['item_name'] for x in ["普通股", "股本"]):
                        return (row['amount'] * 1000) / 10 
            else:
                # 美股直接回傳第一筆找到的數目
                return float(df.iloc[0]['amount'])

        return 1e9 # 預設值

    def get_currency(self):
        return 'TWD' if self.market == 'tw' else 'USD'

    def get_market_price(self):
        """從資料庫抓取最新一期收盤價，確保不受重複日期影響"""
        table_name = "stock_cost" if self.market == 'tw' else "stock_cost_us"
        
        # 使用 Date DESC, id DESC (若有) 確保拿到最後存入的一筆
        query = text(f"""
            SELECT Close 
            FROM {table_name} 
            WHERE number = :symbol 
            ORDER BY Date DESC
            LIMIT 1
        """)
        try:
            with self.op.engine.connect() as conn:
                result = conn.execute(query, {"symbol": self.full_symbol}).fetchone()
                if result:
                    return float(result[0])
        except Exception as e:
            logger.error(f"Error fetching market price for {self.full_symbol}: {e}")
            
        return 0

    def ensure_price_freshness(self):
        """
        不再主動檢查，因為 Dashboard 的 Analyze 按鈕已負責更新。
        此處僅保留作為介面相容性。
        """
        pass

    def _fetch_tw_metrics_cached(self, source: str, cache_key: str, mem_cache: dict, ttl_seconds: int) -> list:
        """共用台股市場指標查詢 (Redis/Django Cache -> In-Process Cache -> CLI/OpenAPI 備援)。"""
        now = time.time()
        all_stocks = None
        try:
            from django.core.cache import cache as django_cache
            all_stocks = django_cache.get(cache_key)
        except Exception:
            pass

        if not all_stocks:
            cached = mem_cache.get(cache_key)
            if cached and (now - cached.get("ts", 0)) < ttl_seconds:
                all_stocks = cached["data"]

        if not all_stocks:
            from stock_Django.data_freshness import fetch_tw_market_metrics_all
            all_stocks = fetch_tw_market_metrics_all(source)
            if all_stocks:
                mem_cache[cache_key] = {"data": all_stocks, "ts": now}
                try:
                    from django.core.cache import cache as django_cache
                    django_cache.set(cache_key, all_stocks, ttl_seconds)
                except Exception:
                    pass

        return all_stocks or []

    def _get_twse_cli_info(self) -> dict:
        """
        內部方法：透過 twse-cli 或官方 OpenAPI 取得台股當前市場指標 (PE, PB, Dividend Yield)。
        僅適用於台灣市場股票 (self.market == 'tw')。
        """
        if self.market != 'tw':
            return {}

        all_stocks = self._fetch_tw_metrics_cached(
            source="twse",
            cache_key="twse_cli_bwibbu_all",
            mem_cache=_TWSE_CLI_CACHE,
            ttl_seconds=_TWSE_CLI_CACHE_TTL_SECONDS,
        )
        if not all_stocks:
            return {}

        target = next(
            (item for item in all_stocks
             if str(item.get("Code", item.get("證券代號", ""))).strip() == self.symbol),
            None
        )
        if not target:
            return {}

        return {
            "pe": clean_finite_float(target.get("PEratio")),
            "pb": clean_finite_float(target.get("PBratio")),
            "dividend_yield": clean_finite_float(target.get("DividendYield")),
        }

    def _get_tpex_cli_info(self) -> dict:
        """
        內部方法：透過 tpex-cli 或官方 OpenAPI 取得上櫃股票當前市場指標 (PE, PB, Dividend Yield)。
        僅適用於台灣市場上櫃股票。
        """
        if self.market != 'tw':
            return {}

        all_stocks = self._fetch_tw_metrics_cached(
            source="tpex",
            cache_key="tpex_cli_peratio_all",
            mem_cache=_TPEX_CLI_CACHE,
            ttl_seconds=_TPEX_CLI_CACHE_TTL_SECONDS,
        )
        if not all_stocks:
            return {}

        target = next(
            (item for item in all_stocks
             if str(item.get("SecuritiesCompanyCode", "")).strip() == self.symbol),
            None
        )
        if not target:
            return {}

        return {
            "pe": clean_finite_float(target.get("PriceEarningRatio")),
            "pb": clean_finite_float(target.get("PriceBookRatio")),
            "dividend_yield": clean_finite_float(target.get("YieldRatio")),
        }

    def _get_metrics_from_db(self) -> dict:
        """從 MySQL stock_metrics 表格中取得本益比、股價淨值比與殖利率數據。
        包含新鮮度檢查 (24 小時)，若過期或無資料則備援透過 CLI 取得最新數據並自動寫回 DB。
        """
        query = text("""
            SELECT pe, pb, dividend_yield, updated_at 
            FROM stock_metrics 
            WHERE market = :market AND symbol = :symbol
        """)
        try:
            with self.op.engine.connect() as conn:
                row = conn.execute(query, {"market": self.market, "symbol": self.symbol}).fetchone()
                if row:
                    pe_val = float(row[0]) if row[0] is not None else None
                    pb_val = float(row[1]) if row[1] is not None else None
                    dy_val = float(row[2]) if row[2] is not None else None
                    from stock_Django.http_security import normalize_dividend_yield_pct
                    dy_val = normalize_dividend_yield_pct(dividend_yield=dy_val, yf_major_version=1) if dy_val is not None else None
                    updated_at = row[3] if len(row) > 3 else None

                    is_stale = False
                    if updated_at is None:
                        is_stale = True
                    else:
                        from datetime import datetime, timedelta
                        if datetime.now() - updated_at > timedelta(hours=24):
                            is_stale = True

                    if not is_stale and (pe_val is not None or pb_val is not None):
                        return {
                            "pe": pe_val,
                            "pb": pb_val,
                            "dividend_yield": dy_val
                        }
        except Exception as e:
            logger.error(f"Error fetching from stock_metrics: {e}")

        # 若 DB 無資料或資料已過期 (> 24 小時)，自動透過 CLI 取得即時 TWSE/TPEx 數據
        cli_info = {}
        if self.market == 'tw':
            if self.full_symbol.endswith('.TWO'):
                cli_info = self._get_tpex_cli_info()
            else:
                cli_info = self._get_twse_cli_info()

        if cli_info and any(v is not None for v in cli_info.values()):
            # 同步更新回寫至 stock_metrics 資料表 (含 NaN/Inf 清洗與 Deadlock 重試)
            try:
                upsert_query = text("""
                    INSERT INTO stock_metrics (market, symbol, pe, pb, dividend_yield, updated_at)
                    VALUES (:market, :symbol, :pe, :pb, :dy, NOW())
                    ON DUPLICATE KEY UPDATE 
                        pe = VALUES(pe), 
                        pb = VALUES(pb), 
                        dividend_yield = VALUES(dividend_yield),
                        updated_at = NOW()
                """)
                params = {
                    "market": self.market,
                    "symbol": self.symbol,
                    "pe": clean_finite_float(cli_info.get("pe"), round_digits=4),
                    "pb": clean_finite_float(cli_info.get("pb"), round_digits=4),
                    "dy": clean_finite_float(cli_info.get("dividend_yield"), round_digits=4),
                }

                def _upsert_single() -> None:
                    with self.op.engine.begin() as conn:
                        conn.execute(upsert_query, params)

                retry_on_deadlock(_upsert_single, max_retries=3, op_name=f"stock_metrics({self.symbol})")
                logger.info(f"[Metrics] Auto-synced live CLI/API metrics for {self.symbol} into stock_metrics DB.")
            except Exception as e_upsert:
                logger.warning(f"[Metrics] Failed to auto-upsert CLI/API metrics into stock_metrics: {e_upsert}")
            return cli_info

        return {}

    def get_historical_multiples(self):
        """估算歷史平均 P/E 與 EV/EBITDA。優先使用資料庫儲存的官方數據。

        資料優先順序：
            Tier 1: stock_metrics 資料表 (定時排程同步)
            Tier 2: 本地歷史計算 (TTM EPS + 當前收盤價)
        """
        # 1. 獲取財務數據
        start_data = self.extract_projection_start()
        if not start_data:
            return {'pe': 15, 'ev_ebitda': 10}

        # 2. 取得當前收盤價
        current_price = self.get_market_price()
        if current_price <= 0:
            return {'pe': 15, 'ev_ebitda': 10}

        # 3. 計算本地 TTM 本益比 (Fallback 基準)
        eps = start_data['net_income'] / max(start_data['shares_outstanding'], 1)
        current_pe = current_price / eps if eps > 0 else 15

        # 4. 優先自資料庫取得最新指標數據，移除即時 CLI 的阻塞呼叫
        db_metrics = self._get_metrics_from_db()
        pe_val = db_metrics.get('pe')
        
        if pe_val and 3.0 < pe_val < 200.0:  # 排除明顯異常值
            avg_pe = max(min(float(pe_val), 80), 5)  # PE 範圍限制在 5~80
            logger.info(
                f"{self.symbol}: 使用資料表最新 PE = {avg_pe:.2f} "
                f"(本地估算 = {current_pe:.2f})"
            )
        else:
            avg_pe = max(min(current_pe, 30), 10)  # 本地計算預設值 (Tier 2)
            logger.info(
                f"{self.symbol}: 使用本地估算 PE = {avg_pe:.2f}"
            )

        # 5. 計算 EV/EBITDA
        ebitda = start_data['ebitda']
        market_cap = current_price * start_data['shares_outstanding']
        ev = market_cap + (start_data['total_debt'] - start_data['cash'])
        current_ev_ebitda = ev / ebitda if ebitda > 0 else 10
        avg_ev_ebitda = max(min(current_ev_ebitda, 20), 8)

        # 6. 計算 P/B 倍數 (優先採用 DB 官方指標，次採用本地 BVPS 推算)
        bvps = float(start_data.get('bvps', 0.0) or 0.0)
        if bvps <= 0 and start_data.get('equity', 0.0) and start_data.get('shares_outstanding', 0):
            bvps = float(start_data['equity']) / max(float(start_data['shares_outstanding']), 1.0)
        current_pb = (current_price / bvps) if (bvps > 0 and current_price > 0) else None
        pb_val = db_metrics.get('pb')
        if pb_val is not None and 0.2 <= float(pb_val) <= 60.0:
            avg_pb = max(min(float(pb_val), 30.0), 0.3)
        elif current_pb is not None and 0.2 <= float(current_pb) <= 60.0:
            avg_pb = max(min(float(current_pb), 30.0), 0.3)
        else:
            avg_pb = None

        return {
            'pe': avg_pe,
            'ev_ebitda': avg_ev_ebitda,
            'pb': avg_pb,
            'current_pe': current_pe,
            'current_ev_ebitda': current_ev_ebitda,
            'current_pb': current_pb,
            # 回傳儲存的數據以供外部前端使用
            'twse_pe': db_metrics.get('pe'),
            'twse_pb': db_metrics.get('pb'),
            'twse_dividend_yield': db_metrics.get('dividend_yield'),
        }

