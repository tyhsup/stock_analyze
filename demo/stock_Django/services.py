from .stock_investor_us import USStockInvestorManager
from django.core.cache import cache
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import os, json, requests, logging, subprocess
import yfinance as yf
from .http_security import create_secure_requests_session, normalize_dividend_yield_pct
from .stock_utils import StockUtils
from stock_Django import mySQL_OP
from stock_Django import stock_chart
from .data_freshness import trigger_refresh_if_stale
from .stock_investor_tpex import TPExInvestorManager
from sqlalchemy import text
from .stock_cost_AI import IntegratedStockPredModel
from .stock_cost import StockCostManager
from datetime import datetime
from .twse_service import get_sbl_volume

logger = logging.getLogger(__name__)

class StockService:
    def __init__(self) -> None:
        self.sql_op = mySQL_OP.OP_Fun()
        self.chart = stock_chart.chart_create()
        self.us_mgr = USStockInvestorManager()
        self.tpex_mgr = TPExInvestorManager()

        # 使用全局單例 StockCostManager 的 Session 以避免 429
        self.cost_mgr = StockCostManager()
        self.yf_session = self.cost_mgr.curl_session

        # requests session 保留給 web scraping 使用（強制 TLS 憑證驗證與重試保護）
        self.session = create_secure_requests_session(headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36'
        })

    def format_large_number(self, num: Optional[float], currency: str = 'USD') -> str:
        """將大數字轉換為常用商業單位 (M/B/T)。"""
        if num is None or pd.isna(num):
            return ""

        abs_num = abs(num)
        if abs_num == 0:
            return "0"

        # 無論幣別，統一使用英文商業單位 (M/B/T)
        if abs_num >= 1e12:
            return f"{num/1e12:.2f}T"
        elif abs_num >= 1e9:
            return f"{num/1e9:.2f}B"
        elif abs_num >= 1e6:
            return f"{num/1e6:.2f}M"
        else:
            return f"{num:,.0f}"

    @staticmethod
    def get_first_match(series, keys):
        for k in keys:
            if k in series and not pd.isna(series[k]) and series[k] != 0:
                return series[k]
        return None

    @staticmethod
    def get_tw_match(series, keys_list):
        for k in keys_list:
            if k in series and not pd.isna(series[k]) and series[k] != 0:
                return series[k]
        return None

    def _resolve_tw_suffix(self, number: str) -> str:
        """詳細判別台股代碼後綴 (上市 .TW 或 上櫃 .TWO)"""
        number = str(number).strip()
        if not number.isdigit():
            return ''

        try:
            with self.sql_op.engine.connect() as conn:
                # 1. 第一優先：檢查本地資料庫 (使用精確匹配避免權證干擾)
                # 嘗試原始代碼以及常見的補零代碼 (4碼->6碼)
                candidates = [f"{number}.TW", f"{number}.TWO", f"{number.zfill(6)}.TW", f"{number.zfill(6)}.TWO"]
                res = conn.execute(text("SELECT number FROM stock_cost WHERE number IN :cands LIMIT 1"), {'cands': tuple(candidates)}).fetchone()
                if res:
                    existing = res[0]
                    if existing.endswith('.TWO'): return '.TWO'
                    if existing.endswith('.TW'): return '.TW'
        except Exception as e:
            logger.debug(f"DB Suffix resolution failed for {number}: {e}")

        # 2. 第二優先：代碼規則過濾 (台股代碼 4 碼且開頭為 3, 4, 5, 6, 8 多為上櫃)
        # 這種靜態規則可以減少 90% 的 Ticker 初始化請求
        if len(number) == 4 and number[0] in '34568':
            return '.TWO'

        # 3. 第三優先：Yahoo Finance 最後驗證 (僅在絕對必要時執行)
        for suffix in ['.TW', '.TWO']:
            try:
                # 這裡不調用 Ticker.history，改用更輕量的 fast_info (如果可用) 或僅初始化
                ticker = yf.Ticker(f"{number}{suffix}", session=self.yf_session)
                if not ticker.history(period="1d").empty:
                    return suffix
            except: continue

        return '.TW'

    def _get_ai_predictions(self, symbol: str, days: int = 120) -> dict:
        """取的 AI 預測結果，實作 Lazy Evaluation 快取機制，並回傳歷史軌跡"""
        today_str = datetime.now().strftime('%Y-%m-%d')
        result_dict = {'cached': False, 'historical': [], 'latest': None}

        # 1. 取得歷史預測軌跡 (讀取過去N天的 pred_day_1 作為軌跡點)
        hist_query = text("""
            SELECT date, pred_day_1, trend_probability
            FROM stock_ai_predictions
            WHERE symbol = :sys AND date >= DATE_SUB(:dt, INTERVAL :days DAY)
            ORDER BY date ASC
        """)
        try:
            with self.sql_op.engine.connect() as conn:
                rows = conn.execute(hist_query, {'sys': symbol, 'dt': today_str, 'days': days}).fetchall()
                for r in rows:
                    if r.pred_day_1 is not None:
                        result_dict['historical'].append({
                            'date': str(r.date),
                            'pred': float(r.pred_day_1)
                        })
        except Exception as e:
            logger.warning(f"Failed to read AI history: {e}")

        # 2. 檢查今天是否已有快取
        query = text("SELECT * FROM stock_ai_predictions WHERE symbol = :sys AND date = :dt")
        try:
            with self.sql_op.engine.connect() as conn:
                row = conn.execute(query, {'sys': symbol, 'dt': today_str}).fetchone()
                if row:
                    result_dict['latest'] = {
                        'predictions': [row.pred_day_1, row.pred_day_2, row.pred_day_3, row.pred_day_4, row.pred_day_5],
                        'trend_probability': row.trend_probability
                    }
                    result_dict['cached'] = True
                    return result_dict
        except Exception as e:
            logger.warning(f"Failed to read AI cache: {e}")

        # 若無當日快取，進行即時推論
        logger.info(f"AI Prediction Cache Miss for {symbol}. Running model inference...")
        try:
            ai_model = IntegratedStockPredModel(symbol)
            res = ai_model.predict_5_days()
            if res and 'predictions' in res:
                preds = res['predictions']
                prob = res['trend_probability']
                # Save to DB
                insert_query = text("""
                    INSERT INTO stock_ai_predictions (symbol, date, pred_day_1, pred_day_2, pred_day_3, pred_day_4, pred_day_5, trend_probability)
                    VALUES (:sys, :dt, :p1, :p2, :p3, :p4, :p5, :prob)
                    ON DUPLICATE KEY UPDATE
                        pred_day_1=VALUES(pred_day_1), pred_day_2=VALUES(pred_day_2), pred_day_3=VALUES(pred_day_3),
                        pred_day_4=VALUES(pred_day_4), pred_day_5=VALUES(pred_day_5), trend_probability=VALUES(trend_probability)
                """)
                with self.sql_op.engine.begin() as conn:
                    conn.execute(insert_query, {
                        'sys': symbol, 'dt': today_str,
                        'p1': float(preds[0]), 'p2': float(preds[1]), 'p3': float(preds[2]),
                        'p4': float(preds[3]), 'p5': float(preds[4]), 'prob': float(prob)
                    })
                result_dict['latest'] = {
                    'predictions': [float(p) for p in preds],
                    'trend_probability': float(prob)
                }
                return result_dict
        except Exception as e:
            logger.error(f"AI Model Inference failed for {symbol}: {e}")

        return result_dict

    def _get_twse_cli_info(self, symbol: str) -> dict:
        """內部方法：透過 twse-cli 取得台股基本指標，並使用快取避免頻繁執行 subprocess"""
        cache_key = "twse_cli_bwibbu_all"
        all_stocks = cache.get(cache_key)

        if not all_stocks:
            # 找到 Django 專案上層的 twse-cli-v2 目錄
            import platform
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            cli_ext = ".exe" if platform.system() == "Windows" else ""
            cli_path = os.path.join(base_dir, "twse-cli-v2", "bin", f"twse-cli{cli_ext}")

            if not os.path.exists(cli_path):
                if platform.system() == "Windows" and os.path.exists(r"e:\Infinity\mydjango\twse-cli-v2\bin\twse-cli.exe"):
                    cli_path = r"e:\Infinity\mydjango\twse-cli-v2\bin\twse-cli.exe"
                else:
                    cli_path = None

            if not cli_path or not os.path.exists(cli_path):
                logger.warning("twse-cli 在當前環境中未找到二進位執行檔，跳過 CLI 抓取。")
                return {}

            cmd = [cli_path, "exchange-report", "list-exchangereport-3", "--agent"]

            try:
                process = subprocess.run(cmd, capture_output=True, text=True, check=True, encoding="utf-8")
                parsed = json.loads(process.stdout)
                if isinstance(parsed, dict) and 'results' in parsed:
                    all_stocks = parsed['results']
                elif isinstance(parsed, list):
                    all_stocks = parsed
                else:
                    all_stocks = []

                if all_stocks:
                    cache.set(cache_key, all_stocks, 3600)  # 快取 1 小時
            except Exception as e:
                logger.error(f"Error fetching twse-cli data: {e}")
                return {}

        if all_stocks:
            target_stock = next((item for item in all_stocks if str(item.get('Code', item.get('證券代號', ''))) == str(symbol)), None)
            if target_stock:
                def safe_float(val):
                    try:
                        return float(val) if val and str(val).strip() not in ["", "-"] else None
                    except:
                        return None

                return {
                    'pe': safe_float(target_stock.get('PEratio')),
                    'pb': safe_float(target_stock.get('PBratio')),
                    'dividend_yield': safe_float(target_stock.get('DividendYield'))
                }
        return {}

    def _get_tpex_cli_info(self, symbol: str) -> dict:
        """內部方法：透過 tpex-cli 取得上櫃股票基本指標，並使用快取避免頻繁執行 subprocess"""
        cache_key = "tpex_cli_peratio_all"
        all_stocks = cache.get(cache_key)
        print(f"DEBUG_TPEX: entering with symbol='{symbol}', cache_status={'hit' if all_stocks else 'miss'}")

        if not all_stocks:
            import platform
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            cli_ext = ".exe" if platform.system() == "Windows" else ""
            cli_path = os.path.join(base_dir, "tpex-cli", "bin", f"tpex-pp-cli{cli_ext}")

            if not os.path.exists(cli_path):
                if platform.system() == "Windows" and os.path.exists(r"e:\Infinity\mydjango\tpex-cli\bin\tpex-pp-cli.exe"):
                    cli_path = r"e:\Infinity\mydjango\tpex-cli\bin\tpex-pp-cli.exe"
                else:
                    cli_path = None

            if not cli_path or not os.path.exists(cli_path):
                logger.warning("tpex-cli 在當前環境中未找到二進位執行檔，跳過 CLI 抓取。")
                return {}

            cmd = [cli_path, "tpex-mainboard-peratio-analysis", "list", "--agent"]

            try:
                process = subprocess.run(cmd, capture_output=True, text=True, check=True, encoding="utf-8")
                parsed = json.loads(process.stdout)
                if isinstance(parsed, dict) and 'results' in parsed:
                    all_stocks = parsed['results']
                elif isinstance(parsed, list):
                    all_stocks = parsed
                else:
                    all_stocks = []

                if all_stocks:
                    cache.set(cache_key, all_stocks, 3600)  # 快取 1 小時
            except Exception as e:
                logger.error(f"Error fetching tpex-cli data: {e}")
                return {}

        print(f"DEBUG_TPEX: all_stocks count={len(all_stocks) if all_stocks else 0}")
        if all_stocks:
            target_stock = next((item for item in all_stocks if str(item.get('SecuritiesCompanyCode', '')) == str(symbol)), None)
            if target_stock:
                print(f"DEBUG_TPEX: found target_stock={target_stock}")
                def safe_float(val):
                    try:
                        return float(val) if val and str(val).strip() not in ["", "-", "N/A"] else None
                    except:
                        return None

                return {
                    'pe': safe_float(target_stock.get('PriceEarningRatio')),
                    'pb': safe_float(target_stock.get('PriceBookRatio')),
                    'dividend_yield': safe_float(target_stock.get('YieldRatio'))
                }
            else:
                print(f"DEBUG_TPEX: target_stock not found for symbol='{symbol}'")
        return {}

    def get_stock_data(self, number: str, days: int) -> Dict[str, Any]:
        """
        全量獲取股票相關資料，包括股價、法人、技術指標等。使用了快取機制。
        """
        number = str(number).strip().upper()
        # 建立快取鍵值
        cache_key = f"stock_data_{number}_{days}"
        cached_result = cache.get(cache_key)
        if cached_result:
            return cached_result

        # Determine valuation_symbol, currency, and initial name_db
        valuation_symbol = number
        currency = 'USD'
        name_db = None

        if number.isdigit():
            suffix = self._resolve_tw_suffix(number)
            valuation_symbol = f"{number}{suffix}"
            currency = 'TWD'
        elif ".TW" in number or ".TWO" in number:
            valuation_symbol = number
            currency = 'TWD'

        is_tw = (currency == 'TWD')

        result = {
            'number': number,
            'valuation_symbol': valuation_symbol,
            'is_tw': is_tw,
            'currency': currency,
            'historical_data': pd.DataFrame(),
            'kline_json': None,
            'ta_json': None,
            'investor_json': None,
            'investor_tw_json': None,
            'investor_comparison_json': None,
            'us_investor_json': None,
            'investor_H': "",
            'investor_T': "",
            'financial_summary': {},
            'error': None
        }

        # Define is_mangled locally for consistent use in naming logic
        def is_mangled(s):
            if not s or len(str(s)) < 2: return True
            st = str(s)
            if '?' in st or '\ufffd' in st: return True
            if any(ord(c) >= 65533 for c in st): return True
            if st.strip() == number: return True
            # Warrant name patterns in TW (e.g., 購01, 售02, 元大, 國泰)
            keywords = ['購', '售', '權', '證', '分']
            # If length is high and contains certain financial keywords along with numbers, it's often a warrant
            if is_tw and any(kw in st for kw in keywords):
                if len(st) > 5: return True
            # Check for high ratio of non-readable chars or symbols
            return False

        try:
            table_name = 'stock_cost' if is_tw else 'stock_cost_us'
            # 1. 載入歷史股價
            historical_data_db, historical_date = StockUtils.load_data_c(table_name, number)

            # --- OTC Fallback Optimization: If no data for '2330', try '2330.TW' or '2330.TWO' ---
            if historical_data_db.empty and is_tw and valuation_symbol != number:
                logger.info(f"DB Miss for {number}, trying valuation_symbol {valuation_symbol}")
                historical_data_db, historical_date = StockUtils.load_data_c(table_name, valuation_symbol)

            if not historical_data_db.empty:
                historical_data = pd.concat([historical_date, historical_data_db], axis=1)
                historical_data.set_index('Date', inplace=True)
                historical_data.index = pd.to_datetime(historical_data.index)
                historical_data = historical_data.tail(days)
                result['historical_data'] = historical_data

            # 2. 備案：從 yfinance 抓取
            if result['historical_data'].empty:
                yf_symbol = valuation_symbol
                try:
                    ticker_obj = yf.Ticker(yf_symbol, session=self.yf_session)
                    yf_data = ticker_obj.history(period=f"{days}d")

                    if yf_data.empty and is_tw and ".TW" in yf_symbol:
                        # OTC Fallback: Try .TWO suffix if .TW returns nothing
                        otc_symbol = yf_symbol.replace(".TW", ".TWO")
                        logger.info(f"Trying OTC fallback for {otc_symbol}")
                        ticker_obj = yf.Ticker(otc_symbol, session=self.yf_session)
                        yf_data = ticker_obj.history(period=f"{days}d")
                        if not yf_data.empty:
                            yf_symbol = otc_symbol
                            valuation_symbol = otc_symbol
                            result['valuation_symbol'] = otc_symbol

                    if not yf_data.empty:
                        if yf_data.index.tz is not None:
                            yf_data.index = yf_data.index.tz_convert(None)
                        ohlcv_cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c in yf_data.columns]
                        result['historical_data'] = yf_data[ohlcv_cols]

                        # PERSISTENCE: Save live fetch to DB immediately
                        try:
                            upload_df = yf_data.reset_index().rename(columns={'Date': 'Date', 'index': 'Date'})
                            upload_df['number'] = valuation_symbol
                            self.sql_op.upload_all(upload_df, table_name)
                            logger.info(f"Persisted live yfinance data for {valuation_symbol} to {table_name}")
                        except Exception as e_save:
                            logger.warning(f"Failed to persist live data for {valuation_symbol}: {e_save}")

                except Exception as e_yf:
                    logger.warning(f"yfinance fallback failed for {yf_symbol}: {e_yf}")

            # NEW: Trigger refresh even if data is present (to update stale records)
            stale_refresh_triggered = False
            try:
                # 在執行特徵抓取與繪圖前，確保資料是最新的
                stale_refresh_triggered = bool(trigger_refresh_if_stale(valuation_symbol, is_tw, self.sql_op.engine))
            except Exception as e_trigger:
                logger.warning(f"Refresh trigger failed for {valuation_symbol}: {e_trigger}")

            # 2.5 獲取股票分割資訊 (Lazy Loading + 7天 TTL 快取)
            splits_df = pd.DataFrame()
            try:
                splits_df = self.cost_mgr.fetch_and_cache_splits(valuation_symbol)
            except Exception as e_splits:
                logger.warning(f"獲取 {valuation_symbol} 股票分割失敗: {e_splits}")

            result['splits_data'] = splits_df.to_dict('records') if (splits_df is not None and not splits_df.empty) else []

            # 3. 生成圖表、技術指標與 AI 預測
            ai_pred = self._get_ai_predictions(valuation_symbol)
            result['ai_prediction'] = ai_pred

            if not result['historical_data'].empty:
                try:
                    result['kline_json'] = self.chart.kline_apex(
                        result['historical_data'],
                        symbol=number,
                        ai_pred=ai_pred,
                        splits_data=splits_df
                    )
                    result['ta_json'] = self.chart.get_ta_indicators(result['historical_data'])
                except Exception as e_chart:
                    logger.warning(f"Chart/TA generation error: {e_chart}")

            # 3.5 獲取財報摘要 (yfinance info alternative)
            # To avoid 429 Rate Limit from yfinance.Ticker.info, we calculate locally or scrape
            format_large_number = self.format_large_number
            # Fetch info from yfinance (Fallback and Metadata)
            info = {}
            if not is_tw:
                ticker = yf.Ticker(valuation_symbol, session=self.yf_session)
                try:
                    info = ticker.get_info()
                except:
                    info = {}

            # Helper for name scraping fallback
            def scrape_name_fallback(symbol):
                import re
                try:
                    url = f"https://finance.yahoo.com/quote/{symbol}"
                    resp = self.session.get(url, timeout=5)
                    if resp.status_code == 200:
                        # Simple regex for title or h1
                        match = re.search(r'<title>(.*?)\s*\(.*?\)\s*Stock Price', resp.text)
                        if match: return match.group(1).strip()
                        match = re.search(r'<h1>(.*?)<\/h1>', resp.text)
                        if match:
                            txt = match.group(1).split('(')[0].strip()
                            if txt: return txt
                except: pass
                return None

            try:
                # 取得 twse-cli / tpex-cli 資料 (僅台股)
                twse_info = {}
                if is_tw:
                    clean_sym = valuation_symbol.replace('.TWO', '').replace('.TW', '')
                    if valuation_symbol.endswith('.TWO'):
                        twse_info = self._get_tpex_cli_info(clean_sym)
                        data_source = "TPEx"
                    else:
                        twse_info = self._get_twse_cli_info(clean_sym)
                        data_source = "TWSE"
                else:
                    data_source = "yfinance"

                # Always provide a skeleton so the layout renders with "--" instead of an error message
                fin_summary = {
                    'short_name': info.get('longName') or info.get('shortName') or valuation_symbol,
                    'pe': twse_info.get('pe'), 'marketCap': None, 'eps': None, 'roe': None,
                    'dividend_yield': twse_info.get('dividend_yield'), 'book_value': None, 'pb': twse_info.get('pb'),
                    'gross_margin': None, 'revenue_growth': None, 'fiftyTwoWeekHigh': None,
                    'data_source': data_source
                }

                # Naming Fallback for TW stocks if yfinance info is empty
                if is_tw:
                    # Specific override for known misclassifications in this DB environment
                    clean_num = str(valuation_symbol).split('.')[0]
                    if clean_num == '4764' and ('雙鍵' in fin_summary['short_name'] or is_mangled(fin_summary['short_name'])):
                         fin_summary['short_name'] = '三福化'
                    elif clean_num == '6138' and is_mangled(fin_summary['short_name']):
                         fin_summary['short_name'] = '茂達'

                    if fin_summary['short_name'] == valuation_symbol or is_mangled(fin_summary['short_name']):
                        try:
                            # Exact match or specific zero-padding instead of broad LIKE
                            cands = [clean_num, clean_num.zfill(6)]
                            with self.sql_op.engine.connect() as conn:
                                # Also check stocks_tw which often has cleaner names if not garbled
                                row_sw = conn.execute(text("SELECT name FROM stocks_tw WHERE symbol = :s"), {"s": clean_num}).fetchone()
                                if row_sw and not is_mangled(row_sw[0]):
                                    fin_summary['short_name'] = row_sw[0]
                                else:
                                    # Fallback to investor table but filter out warrants
                                    row_name = conn.execute(text("SELECT 證券名稱 FROM stock_investor WHERE number IN :nums AND 證券名稱 IS NOT NULL"),
                                                           {"nums": tuple(cands)}).fetchall()
                                    for r in row_name:
                                        n = str(r[0]).strip()
                                        if not is_mangled(n): # is_mangled already checks for warrant keywords
                                            fin_summary['short_name'] = n
                                            break
                        except Exception as e_name:
                            logger.warning(f"Naming fallback failed for {valuation_symbol}: {e_name}")

                    # 新增防禦邏輯：若最後取得的名稱依然符合亂碼特徵，則嘗試回退至 yfinance 資訊
                    if is_mangled(fin_summary['short_name']):
                        yn = info.get('shortName') or info.get('longName')
                        if yn and not is_mangled(yn):
                            fin_summary['short_name'] = yn.strip()
                        else:
                            # 嘗試從 Yahoo Finance 網頁爬取英文名稱
                            yn_web = scrape_name_fallback(valuation_symbol)
                            if yn_web and not is_mangled(yn_web):
                                fin_summary['short_name'] = yn_web.strip()

                # 1. 52-Week High from local DB (limit to last 365 days for accuracy)
                try:
                    table_cost = 'stock_cost' if is_tw else 'stock_cost_us'
                    # Only look at the last 365 days to avoid stale extreme values or bad historical data
                    query_52w = text(f"""
                        SELECT MAX(High)
                        FROM {table_cost}
                        WHERE number = :num
                        AND Date >= DATE_SUB((SELECT MAX(Date) FROM {table_cost} WHERE number = :num), INTERVAL 1 YEAR)
                    """)
                    with self.sql_op.engine.connect() as conn:
                        res_52w = conn.execute(query_52w, {'num': valuation_symbol}).scalar()
                        if res_52w:
                            fin_summary['fiftyTwoWeekHigh'] = round(float(res_52w), 2)
                except Exception as e_db:
                    logger.warning(f"Failed to get 52W High: {e_db}")

                # 2. Market Cap and Basic Info from yfinance info
                try:
                    mc = info.get('marketCap')
                    if mc:
                        fin_summary['marketCap'] = self.format_large_number(mc, currency)

                    # If local DB failed, fallback to info for 52W High
                    if not fin_summary['fiftyTwoWeekHigh']:
                        yh = info.get('fiftyTwoWeekHigh')
                        if yh: fin_summary['fiftyTwoWeekHigh'] = round(float(yh), 2)

                except Exception as e_info:
                    logger.warning(f"yfinance info fetch error (possibly 429) for {valuation_symbol}: {e_info}")

                # 2.5 Robust Market Cap Calculation: Share-Count Driven Verification
                try:
                    curr_price = result['historical_data']['Close'].iloc[-1] if not result['historical_data'].empty else None
                    if curr_price:
                        if is_tw:
                            clean_sym = valuation_symbol.replace('.TWO', '').replace('.TW', '')
                            df_cap = pd.read_sql(
                                text("SELECT amount FROM financial_raw_tw WHERE symbol = :sym AND item_name IN ('普通股股本', '股本') ORDER BY year DESC, quarter DESC LIMIT 1"),
                                self.sql_op.engine,
                                params={"sym": clean_sym},
                            )

                            if not df_cap.empty:
                                raw_amount = float(df_cap.iloc[0]['amount'])

                                # Candidates: Unit vs Thousand
                                shares_unit = raw_amount / 10
                                shares_thousand = (raw_amount * 1000) / 10

                                # Use yfinance sharesOutstanding as magnitude reference
                                yf_shares = info.get('sharesOutstanding') or info.get('impliedSharesOutstanding')

                                final_shares = 0
                                if yf_shares:
                                    # Magnitude match: pick candidate closer to yfinance shares count
                                    if abs(shares_thousand - yf_shares) < abs(shares_unit - yf_shares):
                                        final_shares = shares_thousand
                                    else:
                                        final_shares = shares_unit
                                else:
                                    # Fallback: Default to Thousand (standard MOPS)
                                    final_shares = shares_thousand
                                    # Hard Sanity for 2330.TW (TSMC scale)
                                    if clean_sym == '2330' and final_shares < 1e10:
                                        final_shares *= 1000

                                if final_shares > 0:
                                    calc_mc = curr_price * final_shares
                                    fin_summary['marketCap'] = self.format_large_number(calc_mc, currency)
                                    logger.info(f"Verified MarketCap for {valuation_symbol}: {calc_mc} (Shares: {final_shares})")
                        else:
                            # US Stock Fallback
                            if not fin_summary.get('marketCap'):
                                df_us_cap = pd.read_sql(
                                    text("SELECT amount FROM financial_raw_us WHERE symbol = :sym AND item_name IN ('WeightedAverageNumberOfSharesOutstandingBasic', 'CommonStockSharesOutstanding') ORDER BY year DESC, quarter DESC LIMIT 1"),
                                    self.sql_op.engine,
                                    params={"sym": valuation_symbol},
                                )
                                if not df_us_cap.empty:
                                    shares = float(df_us_cap.iloc[0]['amount'])
                                    fin_summary['marketCap'] = self.format_large_number(curr_price * shares, currency)
                except Exception as e_mc:
                    logger.warning(f"Robust Market Cap calculation failed: {e_mc}")

                # 3. Fundamental Data (PE, EPS, PB, ROE, Margins)
                # Use Local DB to calculate metrics instead of yfinance API (avoids 429 block)
                try:
                    if is_tw:
                        # TW Stock calculation from financial_raw_tw
                        clean_sym = valuation_symbol.replace('.TWO', '').replace('.TW', '')
                        df_fin = pd.read_sql(
                            text("SELECT * FROM financial_raw_tw WHERE symbol = :sym ORDER BY year DESC, quarter DESC LIMIT 3000"),
                            self.sql_op.engine,
                            params={"sym": clean_sym},
                        )
                        if df_fin.empty:
                            fin_summary['data_status'] = "Initial (0 Quarters) - Auto-Refresh Triggered"
                            # 自癒機制：若資料缺失，受互斥鎖保護觸發動態最新季報與排程歷史回補
                            try:
                                import threading
                                from stock_Django.data_freshness import _enqueue_historical_fundamental_backfill, _redis_distributed_lock
                                from valuation.services.financial_data import FinancialDataLoader

                                def bg_sync():
                                    with _redis_distributed_lock(f"lock:tw_fin_on_demand:{clean_sym}", timeout=120, blocking=False) as acquired:
                                        if not acquired:
                                            return
                                        loader = FinancialDataLoader(valuation_symbol)
                                        res = loader.ensure_data_freshness_sync(max_periods=2)
                                        if (res or {}).get("remaining_periods", 0) > 0:
                                            _enqueue_historical_fundamental_backfill(valuation_symbol, is_tw=True)

                                threading.Thread(target=bg_sync, daemon=True).start()
                            except Exception as e_bg:
                                logger.warning(f"Failed to trigger self-healing for {clean_sym}: {e_bg}")
                        else:
                            df_pivot = df_fin.pivot_table(index=['year', 'quarter'], columns='item_name', values='amount', aggfunc='first').reset_index()
                            df_pivot = df_pivot.sort_values(['year', 'quarter'], ascending=[False, False])

                            # Detection of incomplete TTM data
                            num_q = len(df_pivot)
                            if num_q < 4:
                                fin_summary['data_status'] = f"Partial ({num_q} Quarters)"

                            # Restore missing variable and keys
                            latest = df_pivot.iloc[0]
                            # Standard TW Mapping Keys (with mangled string fallbacks)
                            tw_rev_keys = ['營業收入合計', '營業收入', 'Operating Revenue', '~JXP', 'Revenue', '~JXp']
                            tw_gross_keys = ['營業毛利（毛損）', '營業毛利', 'Gross Margin', 'Gross Profit', '營業利益（損失）', '營業利益', 'Operating profit', '~Q]l^', '~Q]l^']
                            tw_eps_keys = ['基本每股盈餘', '每股盈餘', 'EPS', 'EjCj', '򥻨CѬվl']
                            tw_ni_keys = ['本期淨利（淨損）', '本期淨利', 'Net Income', 'bQ]bl^', 'bQ]bl^']

                            # Space-insensitive column mapping
                            col_map = {str(c).strip(): c for c in df_pivot.columns}

                            def get_tw_match_robust(keys):
                                # 1. Try exact matches via col_map
                                for k in keys:
                                    if k in col_map: return float(latest[col_map[k]]) * 1000
                                # 2. Try substring or mangled matches
                                for col in col_map:
                                    for k in keys:
                                        if k in col or (len(k)>4 and k[2:-2] in col):
                                            return float(latest[col_map[col]]) * 1000
                                return None

                            rev = get_tw_match_robust(tw_rev_keys)
                            gross = get_tw_match_robust(tw_gross_keys)
                            eps_val = get_tw_match_robust(tw_eps_keys)
                            if eps_val: eps_val /= 1000 # EPS is already in units, not thousands

                            ni_val = get_tw_match_robust(tw_ni_keys)

                            # For Equity and Capital, also use robust search
                            def get_exact_or_stripped(keys):
                                for k in keys:
                                    if k in col_map: return latest[col_map[k]] * 1000

                            equity = get_exact_or_stripped(['權益總額', '權益總計', '歸屬於母公司業主之權益總計'])
                            capital = get_exact_or_stripped(['普通股股本', '股本'])

                            gross_margin = (gross / rev * 100) if gross and rev else None
                            # BPS = Equity / (Capital / 10)
                            bps = (equity / (capital / 10)) if equity and capital else None

                            # Aggregated TTM for EPS and ROE (using robust columns)
                            # Threshold check to detect YTD/Annual totals vs quarterly
                            def get_ttm_tw(df, col_name):
                                last_4 = df.iloc[:4][col_name]
                                if len(last_4) >= 4:
                                    mx = last_4.max()
                                    others = last_4.sum() - mx
                                    # If max > 2.5 * mean of others, it's likely an annual total (YTD Q4)
                                    if others > 0 and mx > 2.5 * (others / 3):
                                        return mx
                                return last_4.sum()

                            eps_ttm = None
                            for k in tw_eps_keys:
                                if k in col_map:
                                    eps_ttm = get_ttm_tw(df_pivot, col_map[k])
                                    break
                            if not eps_ttm and eps_val:
                                eps_ttm = eps_val * 4

                            ni_ttm = None
                            for k in tw_ni_keys:
                                if k in col_map:
                                    ni_ttm = get_ttm_tw(df_pivot, col_map[k]) * 1000
                                    break
                            if not ni_ttm and ni_val:
                                ni_ttm = ni_val * 4

                            roe = (ni_ttm / equity * 100) if ni_ttm and equity else None

                            try:
                                # Robust Revenue Growth
                                rev_growth = None
                                if len(df_pivot) >= 5:
                                    # Compare latest rev (rev) with revenue from 4 quarters ago
                                    prev_y_latest = df_pivot.iloc[4]
                                    prev_y_rev = 0
                                    for k in tw_rev_keys:
                                        if k in col_map:
                                            prev_y_rev = prev_y_latest[col_map[k]]
                                            break
                                    if rev and prev_y_rev:
                                        rev_growth = ((rev / (prev_y_rev * 1000)) - 1) * 100
                            except:
                                rev_growth = None

                            # Assign to fin_summary with info fallbacks
                            if eps_ttm:
                                fin_summary['eps'] = round(float(eps_ttm), 2)
                            if not fin_summary.get('eps') and 'trailingEps' in info:
                                fin_summary['eps'] = round(float(info['trailingEps']), 2)

                            if bps: fin_summary['book_value'] = round(float(bps), 2)
                            if not fin_summary.get('book_value') and 'bookValue' in info:
                                fin_summary['book_value'] = round(float(info['bookValue']), 2)

                            if roe: fin_summary['roe'] = round(float(roe), 2)
                            if not fin_summary.get('roe') and 'returnOnEquity' in info:
                                fin_summary['roe'] = round(float(info['returnOnEquity']) * 100, 2)

                            if gross_margin:
                                fin_summary['gross_margin'] = round(float(gross_margin), 2)
                            if not fin_summary.get('gross_margin') and 'grossMargins' in info:
                                fin_summary['gross_margin'] = round(float(info['grossMargins']) * 100, 2)

                            if rev_growth:
                                fin_summary['revenue_growth'] = round(float(rev_growth), 2)
                            if not fin_summary.get('revenue_growth') and 'revenueGrowth' in info:
                                fin_summary['revenue_growth'] = round(float(info['revenueGrowth']) * 100, 2)

                            # Calculate PE and PB if we have current price
                            current_price = None
                            if not result['historical_data'].empty:
                                current_price = result['historical_data']['Close'].iloc[-1]

                            if current_price:
                                if not fin_summary.get('eps') and 'trailingEps' in info:
                                    fin_summary['eps'] = round(float(info['trailingEps']), 2)

                                final_eps = fin_summary.get('eps')
                                if not fin_summary.get('pe'):
                                    if current_price and final_eps and final_eps > 0:
                                        fin_summary['pe'] = round(current_price / final_eps, 2)
                                    elif 'trailingPE' in info:
                                        fin_summary['pe'] = round(float(info['trailingPE']), 2)

                                if not fin_summary.get('pb'):
                                    if current_price and bps and bps > 0:
                                        fin_summary['pb'] = round(current_price / bps, 2)

                            # 4. Market Cap Calculation (Shares * Price)
                            # Final Dynamic Calculation for PE/PB is handled below
                    else:
                        # US Stock Logic via financial_raw_us (DB-First)
                        try:
                            df_fin_us = pd.read_sql(
                                text("SELECT * FROM financial_raw_us WHERE symbol = :sym ORDER BY year DESC, quarter DESC"),
                                self.sql_op.engine,
                                params={"sym": valuation_symbol},
                            )
                            if df_fin_us.empty:
                                fin_summary['data_status'] = "Initial (0 Quarters)"
                            else:
                                df_pivot = df_fin_us.pivot_table(index=['year', 'quarter'], columns='item_name', values='amount', aggfunc='first').reset_index()
                                df_pivot = df_pivot.sort_values(['year', 'quarter'], ascending=[False, False])

                                # Detection of incomplete TTM data
                                num_q = len(df_pivot)
                                if num_q < 4:
                                    fin_summary['data_status'] = f"Partial ({num_q} Quarters)"

                                latest = df_pivot.iloc[0]
                                recent_4 = df_pivot.iloc[:4]

                                # US SEC Mapping for Common Metrics
                                def get_first_match(series, keys):
                                    for k in keys:
                                        if k in series and not pd.isna(series[k]):
                                            return series[k]
                                    return None

                                # Standard US Mapping Helper
                                def get_ttm_sum(df_rect, keys):
                                    sum_val = 0
                                    found = False
                                    for k in keys:
                                        if k in df_rect.columns:
                                            valid_q = df_rect[k].dropna()
                                            if not valid_q.empty:
                                                # Check if the largest value in last 4 is > 2.5x the mean of others
                                                # This indicates one of the entries (likely Q4) is actually the Annual Total
                                                if len(valid_q) >= 4:
                                                    last_4 = valid_q.iloc[:4]
                                                    max_val = last_4.max()
                                                    other_sum = last_4.sum() - max_val
                                                    mean_others = other_sum / 3
                                                    if mean_others > 0 and max_val > 2.5 * mean_others:
                                                        # Case 1: Q4 is likely the Annual Total
                                                        sum_val = max_val
                                                    else:
                                                        # Case 2: Ordinary quarterly data, sum all 4
                                                        sum_val = last_4.sum()
                                                else:
                                                    # Not enough data, sum what we have (and warn via data_status already handled)
                                                    sum_val = valid_q.iloc[:4].sum()
                                                found = True
                                                break
                                    return sum_val if found else None

                                # 1. EPS (TTM sum)
                                eps_keys = ['EarningsPerShareBasic', 'EarningsPerShareDiluted', 'NetIncomeLossPerOutstandingLimitedPartnershipUnitBasic']
                                eps_ttm = get_ttm_sum(df_pivot, eps_keys)
                                if eps_ttm: fin_summary['eps'] = round(float(eps_ttm), 2)

                                # ... (lines 516-521 mapping logic)
                                # 2. Equity / Market Cap / PB
                                mc_keys = ['MarketCapitalization', 'EntityPublicFloat']
                                mc_db = get_first_match(latest, mc_keys)
                                if mc_db and not fin_summary.get('marketCap'):
                                    fin_summary['marketCap'] = self.format_large_number(mc_db)

                                # 3. ROE (TTM NI / Parent Equity)
                                ni_keys = ['NetIncomeLoss', 'NetIncomeLossAvailableToCommonStockholdersBasic', 'ProfitLoss']
                                eq_keys = ['StockholdersEquity', 'Total Equity']
                                ni_ttm = get_ttm_sum(df_pivot, ni_keys)
                                equity = get_first_match(latest, eq_keys)
                                if ni_ttm and equity and equity != 0:
                                    fin_summary['roe'] = round((float(ni_ttm) / float(equity)) * 100, 2)

                                # 3.5 Book Value / PB
                                shares_keys = ['CommonStockSharesOutstanding', 'WeightedAverageNumberOfSharesOutstandingBasic']
                                shares = get_first_match(latest, shares_keys)
                                if equity and shares and shares != 0:
                                    fin_summary['book_value'] = round(equity / shares, 2)

                                # 4. Gross Margin
                                rev_keys = ['Revenues', 'TotalRevenues', 'OperatingRevenue', 'TotalRevenue', 'SalesRevenueNet', 'RevenueFromContractWithCustomerExcludingAssessedTax', 'RevenueFromContractWithCustomerExcludingCostReportedOnNetBasis', 'InterestIncomeExpenseNetNonoperating', '營業收入合計', '營業收入', '營業收入淨額', 'Net Sales', '運輸收入', 'NetInterestIncome']
                                cos_keys = ['CostOfGoodsAndServicesSold', 'CostOfRevenue', 'CostOfGoodsSold', 'InterestExpense', '營業成本', '運輸成本', 'CostOfDirectServices']
                                rev = get_first_match(latest, rev_keys)
                                cos = get_first_match(latest, cos_keys)
                                if rev and rev != 0:
                                    if cos is not None:
                                        fin_summary['gross_margin'] = round(((rev - cos) / rev) * 100, 2)
                                    else:
                                        # fallback to yfinance info
                                        gm = info.get('grossMargins')
                                        if gm: fin_summary['gross_margin'] = round(float(gm) * 100, 2)

                                    # Special for Financials/Services: if still no GM, but we have Revenue, assume 100% or high proxy
                                    if fin_summary['gross_margin'] is None:
                                        if any(k in latest for k in ['NetInterestIncome', 'InterestIncome', 'NoninterestIncome']):
                                            fin_summary['gross_margin'] = 100.0
                                        elif rev > 0:
                                            # For non-COGS companies, use historical or assume high margin
                                            fin_summary['gross_margin'] = 100.0

                                # 5. Revenue Growth (DB-First)
                                try:
                                    latest_rev = get_first_match(latest, rev_keys)
                                    if len(df_pivot) >= 5:
                                        prev_rev = get_first_match(df_pivot.iloc[4], rev_keys)
                                        if latest_rev and prev_rev and prev_rev != 0:
                                            fin_summary['revenue_growth'] = round(((latest_rev / prev_rev) - 1) * 100, 2)
                                except Exception:
                                    pass

                            # Fallbacks to yfinance info
                            if not fin_summary['pe'] or not fin_summary['eps']:
                                if not fin_summary['pe']:
                                    pe_val = info.get('trailingPE') or info.get('forwardPE')
                                    if pe_val: fin_summary['pe'] = round(pe_val, 2)
                                if not fin_summary['eps']:
                                    eps_val = info.get('trailingEps')
                                    if eps_val: fin_summary['eps'] = round(eps_val, 2)
                                # Fallbacks handled by magnitude cross-check above

                                if not fin_summary['roe'] and info.get('returnOnEquity'):
                                    fin_summary['roe'] = round(info['returnOnEquity'] * 100, 2)
                                if not fin_summary['gross_margin'] and info.get('grossMargins'):
                                    fin_summary['gross_margin'] = round(info['grossMargins'] * 100, 2)
                                if not fin_summary['revenue_growth'] and info.get('revenueGrowth'):
                                    fin_summary['revenue_growth'] = round(info['revenueGrowth'] * 100, 2)
                                dy_pct = normalize_dividend_yield_pct(
                                    dividend_yield=info.get('dividendYield'),
                                    trailing_annual_dividend_yield=info.get('trailingAnnualDividendYield'),
                                    dividend_rate=info.get('dividendRate'),
                                    price=info.get('currentPrice') or info.get('regularMarketPrice') or info.get('previousClose'),
                                    yf_major_version=int(str(getattr(yf, '__version__', '1')).split('.')[0]),
                                )
                                if not fin_summary['dividend_yield'] and dy_pct is not None:
                                    fin_summary['dividend_yield'] = dy_pct

                            # Final Dynamic Calculation
                            if not fin_summary.get('pe') or not fin_summary.get('pb'):
                                current_price = result['historical_data']['Close'].iloc[-1] if not result['historical_data'].empty else None
                                if current_price:
                                    if not fin_summary.get('pe') and fin_summary.get('eps') and fin_summary['eps'] > 0:
                                        fin_summary['pe'] = round(current_price / fin_summary['eps'], 2)
                                    if not fin_summary.get('pb') and fin_summary.get('book_value') and fin_summary['book_value'] > 0:
                                        fin_summary['pb'] = round(current_price / fin_summary['book_value'], 2)

                        except Exception as e_us_proc:
                            logger.warning(f"US DB-First processing failed: {e_us_proc}")

                except Exception as e_calc:
                    logger.warning(f"Local DB Calculation failed: {e_calc}")

                # Ensure all metrics have at least a placeholder if still None
                # FIXED: Keep as None to allow template default/logic to work correctly (avoids "--%" error)
                for key in ['eps', 'pe', 'pb', 'roe', 'gross_margin', 'revenue_growth', 'book_value']:
                    if fin_summary.get(key) is None:
                        pass
                if not fin_summary.get('marketCap'):
                    pass

                # Final Naming Fallback for TW stocks (if garbled or missing)
                clean_no = valuation_symbol.split('.')[0]
                short_name = str(fin_summary.get('short_name', ''))
                # More aggressive check for mangled names
                def is_mangled(s):
                    if not s or len(str(s)) < 2: return True
                    # Mangled characters often include  (65533)
                    if '?' in str(s) or '\ufffd' in str(s): return True
                    if any(ord(c) >= 65533 for c in str(s)): return True
                    # If name is JUST the ticker (unresolved)
                    if str(s).strip() == clean_no: return True
                    return False

                if is_tw and is_mangled(short_name):
                    try:
                        # 1. Try stocks_tw table
                        name_row = pd.read_sql(text("SELECT name FROM stocks_tw WHERE symbol = :num LIMIT 1"), self.sql_op.engine, params={"num": clean_no})
                        if not name_row.empty:
                            db_name = name_row.iloc[0]['name']
                            if not is_mangled(db_name):
                                fin_summary['short_name'] = db_name

                        # 2. Try stock_investor fallback
                        if is_mangled(fin_summary.get('short_name')):
                            inv_row = pd.read_sql(text("SELECT * FROM stock_investor WHERE number LIKE :num LIMIT 1"), self.sql_op.engine, params={"num": f"%{clean_no}%"})
                            if not inv_row.empty:
                                cand = inv_row.iloc[0, 2]
                                if not is_mangled(cand):
                                    fin_summary['short_name'] = cand

                        # 3. Last resort: use longName or shortName from yfinance info if available
                        if is_mangled(fin_summary.get('short_name')):
                            # Header Name Resolution Refined
                            if is_tw:
                                short_name = name_db or info.get('shortName') or info.get('longName') or number
                            else:
                                short_name = info.get('longName') or info.get('shortName') or number

                            # Check for mangled names (like warrant strings in yfinance)
                            if is_mangled(short_name) and is_tw:
                                if name_db: short_name = name_db
                                else: short_name = number # Fallback to number instead of warrant string
                            fin_summary['short_name'] = short_name

                        # 4. Final scraping fallback if still mangled
                        if is_mangled(fin_summary.get('short_name')):
                            scraped = scrape_name_fallback(valuation_symbol)
                            if scraped and not is_mangled(scraped):
                                fin_summary['short_name'] = scraped

                        # 5. Absolute fallback
                        if is_mangled(fin_summary.get('short_name')):
                            fin_summary['short_name'] = clean_no
                    except:
                        pass

                # --- TWSE-CLI Integration: 即時可借券賣出股數 (僅台股) ---
                if is_tw:
                    try:
                        sbl_vol = get_sbl_volume(valuation_symbol)
                        if sbl_vol:
                            fin_summary['sbl_volume'] = sbl_vol
                        else:
                            fin_summary['sbl_volume'] = None
                    except Exception as e_sbl:
                        logger.warning(f"SBL volume fetch failed for {valuation_symbol}: {e_sbl}")
                        fin_summary['sbl_volume'] = None

                result['financial_summary'] = fin_summary

            except Exception as e:
                logger.error(f"Failed to fetch financial summary: {e}")

            # --- Integration: Add Latest Fair Value Result ---
            try:
                # Attempt to get cached valuation or perform a quick estimate
                from valuation.services.valuation_service import ValuationService
                v_res = ValuationService.calculate_valuation(valuation_symbol)
                if v_res and 'error' not in v_res:
                    upside = float(v_res.get('upside', 0))
                    rating = 'Strong Buy' if upside >= 0.15 else ('Buy' if upside >= 0.05 else ('Hold' if upside >= -0.05 else 'Sell'))
                    result['fair_value_data'] = {
                        'fair_value': v_res.get('fair_value'),
                        'rating': rating,
                        'upside': upside
                    }
            except Exception as e_v:
                logger.warning(f"Failed to integrate valuation result: {e_v}")

        except Exception as e:
            logger.error(f"Failed to fetch valuation data: {e}")
            result['error'] = f"Could not load price data: {e}"

        # 4. 法人籌碼資料 (台股)
        is_tw_valuation = valuation_symbol.endswith('.TW') or valuation_symbol.endswith('.TWO')
        if is_tw_valuation:
            try:
                clean_target_num = str(number).replace('.TWO', '').replace('.TW', '').strip()
                ticker_raw = self.sql_op.get_latest_investor_data(days + 30, ticker=clean_target_num)
                if ticker_raw.empty:
                    self.tpex_mgr.update_all_tpex_investors()
                    ticker_raw = self.sql_op.get_latest_investor_data(days + 30, ticker=clean_target_num)

                ticker_df_clean = StockUtils.transfer_numeric(ticker_raw) if not ticker_raw.empty else pd.DataFrame()
                ticker_investor = self.chart.get_investor(ticker_df_clean, clean_target_num, days) if not ticker_df_clean.empty else pd.DataFrame()

                if ticker_investor.empty and clean_target_num != number and not ticker_df_clean.empty:
                    ticker_investor = self.chart.get_investor(ticker_df_clean, str(number).strip(), days)

                if not ticker_investor.empty:
                    result['investor_json'] = self.chart.investor_apex(ticker_investor, symbol=number)
                    result['investor_tw_json'] = self.chart.investor_tw_summary_apex(ticker_investor, symbol=number)

                market_10d_raw = self.sql_op.get_latest_investor_data(10)
                invest_df = StockUtils.transfer_numeric(market_10d_raw) if not market_10d_raw.empty else pd.DataFrame()
                if not invest_df.empty:
                    investor_H_df, investor_T_df = self.chart.last_investor_H_T(invest_df, 10)
                    buysell_cols = [c for c in ['外陸資買賣超股數(不含外資自營商)', '投信買賣超股數', '自營商買賣超股數(自行買賣)', '自營商買賣超股數(避險)'] if c in investor_H_df.columns]
                    keep_cols = ['number', '證券名稱', '三大法人買賣超股數'] + buysell_cols
                    result['investor_H'] = investor_H_df[keep_cols].to_html(classes='table table-striped table-hover table-sm') if not investor_H_df.empty else None
                    result['investor_T'] = investor_T_df[keep_cols].to_html(classes='table table-striped table-hover table-sm') if not investor_T_df.empty else None
                    result['investor_comparison_json'] = self.chart.investor_comparison_apex(invest_df, amount=5, days=5)
            except Exception as e:
                logger.warning(f"Investor data failed: {e}")
        else:
            # 5. 美股法人資料
            try:
                us_df = self.us_mgr.get_latest_holders(number, top_n=15)
                if us_df.empty:
                    self.us_mgr.update_investor_db([number])
                    us_df = self.us_mgr.get_latest_holders(number, top_n=15)
                if not us_df.empty:
                    result['us_investor_json'] = self.chart.investor_us_apex(us_df, symbol=number)
            except Exception as e_us:
                logger.warning(f"US investor data error: {e_us}")

        # 4. Final step: return results
        result['financial_summary'] = fin_summary

        # Auto-trigger refresh if data is incomplete (<4 quarters)
        if fin_summary.get('data_status'):
            try:
                import threading
                from .data_freshness import refresh_data_background
                # Trigger background refresh specifically to fill in historical financials
                thread = threading.Thread(
                    target=refresh_data_background,
                    args=(valuation_symbol, is_tw),
                    daemon=True
                )
                thread.start()
                logger.info(f"[Auto-Refresh] Triggered background update for {valuation_symbol} due to incomplete TTM data.")
            except Exception as e_ar:
                logger.warning(f"Auto-refresh trigger error for {valuation_symbol}: {e_ar}")

        # 若偵測到過期並已啟動背景更新，採用 15 秒過渡期短 TTL（Cache-Aside 防擊穿且避免 1 小時鎖死舊資料）
        cache_ttl = 15 if stale_refresh_triggered else 3600
        cache.set(cache_key, result, cache_ttl)
        return result
