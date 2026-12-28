import math
import requests
from bs4 import BeautifulSoup
import pandas as pd
import logging
import os
import sys
import time
import random
import re
from datetime import datetime
from typing import Optional
from sqlalchemy import text

try:
    from .http_security import (
        create_secure_curl_session,
        create_secure_requests_session,
        redact_error_summary,
        safe_http_get,
        validate_ticker_symbol,
    )
except ImportError:
    from stock_Django.http_security import (
        create_secure_curl_session,
        create_secure_requests_session,
        redact_error_summary,
        safe_http_get,
        validate_ticker_symbol,
    )

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

# Fix import path when run directly
try:
    from . import mySQL_OP
except ImportError:
    try:
        from stock_Django import mySQL_OP
    except ImportError:
        import mySQL_OP
from .stock_cost import StockCostManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

class USStockInvestorManager:
    def __init__(self):
        self.sql_op = mySQL_OP.OP_Fun()
        # 使用全局單例共享 Session
        self.cost_mgr = StockCostManager()
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Connection': 'keep-alive',
        }
        # 設定帶有 TLS 憑證驗證、SSRF 防護與 5xx 重試策略之 Session
        self.session = create_secure_requests_session(
            headers=self.headers,
            retries=3,
            backoff_factor=1.0,
        )

    def get_shares_outstanding(self, ticker: str) -> int:
        """
        Fetch total shares outstanding.
        First tries to reconstruct from local DB institutional holding data.
        Falls back to yfinance with anti-429 delay & wait.
        """
        # 1. 優先由本地 DB 歷史持股反推 (shares_outstanding = shares / pct_out)
        try:
            query = """
            SELECT shares, pct_out FROM stock_investor_us 
            WHERE ticker = :ticker AND pct_out > 0.0
            ORDER BY date DESC LIMIT 1
            """
            with self.sql_op.engine.connect() as conn:
                res = conn.execute(text(query), {"ticker": ticker.upper()}).fetchone()
                if res and res[0] and res[1]:
                    shares_held = res[0]
                    pct = res[1]
                    shares_out = int(shares_held / pct)
                    if shares_out > 0:
                        logger.info(f"{ticker}: 優先使用本地 DB 機構持股還原之發行股數: {shares_out:,}")
                        return shares_out
        except Exception as e:
            logger.debug(f"由本地 DB 還原發行股數失敗: {e}")

        if not HAS_YFINANCE:
            logger.warning("yfinance not installed — cannot calculate pct_out.")
            return 0

        # 2. 本地無資料，使用 yfinance 並加入隨機延遲以防 429
        import random
        time.sleep(random.uniform(2.0, 5.0))
        
        try:
            # 統一使用共享 Session
            _yf_session = self.cost_mgr.curl_session
            ticker_obj = yf.Ticker(ticker, session=_yf_session)
            info = ticker_obj.fast_info
            shares = getattr(info, 'shares', None) or 0
            
            # 如果 fast_info 拿不到，嘗試 info (雖然慢一點但較完整)
            if not shares:
                 shares = ticker_obj.info.get('sharesOutstanding', 0)
                 
            if shares:
                logger.info(f"{ticker}: shares_outstanding = {shares:,}")
                return int(shares)
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "Too Many Requests" in err_msg:
                logger.warning(f"偵測到 yfinance 頻率限制 (429)，等待 60 秒後繼續...")
                time.sleep(60)
            logger.debug(f"Error fetching shares for {ticker}: {e}")
            pass

        # Slower fallback using full info
        try:
            _yf_session = create_secure_curl_session()
            info = yf.Ticker(ticker, session=_yf_session).info
            shares = (
                info.get('sharesOutstanding')
                or info.get('impliedSharesOutstanding')
                or 0
            )
            if shares:
                logger.info(f"{ticker}: shares_outstanding = {shares:,} (info)")
                return int(shares)
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "Too Many Requests" in err_msg:
                logger.warning(f"偵測到 yfinance 頻率限制 (429)，等待 60 秒後繼續...")
                time.sleep(60)
            logger.warning(f"{ticker}: yfinance failed: {e}")

        return 0

    def scrape_market_cap_from_stockzoa(self, ticker: str, soup) -> int:
        """
        Try to extract market cap from the already-fetched Stockzoa page soup.
        Returns 0 if not found.
        """
        try:
            # Look for market cap stat box (varies by page layout)
            for tag in soup.find_all(['span', 'div', 'td', 'p']):
                text = tag.get_text(strip=True).lower()
                if 'market cap' in text:
                    # Find next sibling or child with numeric value
                    sibling = tag.find_next_sibling()
                    if sibling:
                        val_text = sibling.get_text(strip=True)
                        # Parse values like "$3.1T", "$450B"
                        val_text = val_text.replace('$', '').replace(',', '').strip()
                        mult = 1
                        if val_text.endswith('T'):
                            mult = 1_000_000_000_000
                            val_text = val_text[:-1]
                        elif val_text.endswith('B'):
                            mult = 1_000_000_000
                            val_text = val_text[:-1]
                        elif val_text.endswith('M'):
                            mult = 1_000_000
                            val_text = val_text[:-1]
                        try:
                            return int(float(val_text) * mult)
                        except ValueError:
                            pass
        except Exception:
            pass
        return 0

    def estimate_shares_outstanding_from_data(self, df: pd.DataFrame) -> int:
        """
        Fallback: estimate shares_outstanding from the scraped data.
        Uses median implied price (value_usd / shares) across all holders.
        Then scales up total institutional value by ~1/0.75 since institutions
        typically own ~75% of large-cap US stock outstanding shares.
        """
        try:
            valid = df[(df['shares'] > 0) & (df['value_usd'] > 0)].copy()
            if valid.empty:
                return 0
            valid['implied_price'] = valid['value_usd'] / valid['shares']
            # Filter out outliers (price within 3 std deviations of median)
            median_price = valid['implied_price'].median()
            if median_price <= 0:
                return 0
            total_institutional_value = df['value_usd'].sum()
            total_institutional_shares = df['shares'].sum()
            # Use total shares directly, scaled up assuming ~75% institutional ownership
            INSTITUTIONAL_OWNERSHIP_ASSUMPTION = 0.75
            estimated_shares = total_institutional_shares / INSTITUTIONAL_OWNERSHIP_ASSUMPTION
            logger.info(
                f"Fallback estimation: inst_shares={total_institutional_shares:,}, "
                f"assumed_inst_pct={INSTITUTIONAL_OWNERSHIP_ASSUMPTION:.0%}, "
                f"estimated_total_shares={estimated_shares:,.0f}"
            )
            return int(estimated_shares)
        except Exception as e:
            logger.warning(f"Could not estimate shares_outstanding from data: {e}")
            return 0

    def init_db(self):
        """Create stock_investor_us table if not exists"""
        create_sql = """
        CREATE TABLE IF NOT EXISTS stock_investor_us (
            id INT AUTO_INCREMENT PRIMARY KEY,
            ticker VARCHAR(20),
            date DATE,
            fetch_date DATE,
            holder_name VARCHAR(255),
            shares BIGINT,
            pct_out FLOAT,
            value_usd BIGINT,
            change_shares BIGINT,
            change_pct FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE KEY ticker_holder (ticker, holder_name, date)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
        try:
            with self.sql_op.engine.connect() as conn:
                conn.execute(text(create_sql))
                conn.commit()
            logger.info("stock_investor_us table ready.")
        except Exception as e:
            logger.error(f"Error initializing DB: {e}")

    @staticmethod
    def compute_change_shares(
        curr_shares: Optional[int],
        prev_shares: Optional[int] = None,
        sec_13f_change: Optional[int] = None,
        change_pct: Optional[float] = None,
    ) -> Optional[int]:
        """
        計算美股機構持股股數變動 (change_shares)。

        優先順序：
        1. 同機構前期快照精確差值 (curr_shares - prev_shares)
        2. SEC 13F 申報明細之精確變動股數 (sec_13f_change)
        3. 經合理區間驗證之 change_pct 代數反推（排除 0% 未驗證與 ±100% 曖昧新倉/清倉標記）
        4. 資料不足時明確回傳 None（禁止強制寫入 0 誤導為無變動）
        """
        if curr_shares is None:
            return None
        try:
            curr_val = int(curr_shares)
        except (TypeError, ValueError):
            return None
        if curr_val < 0:
            return None

        if prev_shares is not None:
            try:
                prev_val = int(prev_shares)
                if prev_val >= 0:
                    return curr_val - prev_val
            except (TypeError, ValueError):
                pass

        if sec_13f_change is not None:
            try:
                sec_f = float(sec_13f_change)
                if math.isfinite(sec_f):
                    return int(round(sec_f))
            except (TypeError, ValueError):
                pass

        if change_pct is not None:
            try:
                pct = float(change_pct)
            except (TypeError, ValueError):
                pct = float("nan")
            if math.isfinite(pct):
                # 排除 <= -100%（除零風險）、> 5000% 極端值、0% 未確認及 ±100% 新建倉/清倉曖昧值
                if abs(pct) >= 1e-9 and abs(abs(pct) - 1.0) >= 1e-6 and -1.0 < pct <= 50.0:
                    prev_est = curr_val / (1.0 + pct)
                    if math.isfinite(prev_est) and prev_est >= 0:
                        return int(round(curr_val - prev_est))

        return None

    def fetch_institutional_holders(self, ticker: str) -> pd.DataFrame:
        """
        Fetch institutional holders from Stockzoa.com using requests.Session with Retry and BeautifulSoup.
        Stockzoa is confirmed to be scrapable with requests.
        """
        ticker = validate_ticker_symbol(ticker)
        # Stockzoa uses lowercase ticker in URL
        url = f"https://stockzoa.com/ticker/{ticker.lower()}/"
        
        # 隨機延遲 2-5 秒防爬蟲限制
        time.sleep(random.uniform(2.0, 5.0))
        
        try:
            logger.info(f"Fetching Stockzoa data for {ticker}...")
            response = safe_http_get(url, session=self.session, headers=self.headers, timeout=(5, 15))
            
            if response.status_code == 404:
                logger.warning(f"{ticker}: HTTP 404 Not Found (該標的無機構持股資料)")
                return pd.DataFrame()
            
            # 設定正確編碼防止 Unicode 解碼問題
            response.encoding = response.apparent_encoding or 'utf-8'
            
            # 若為 5xx 或其他 HTTP 異常狀態碼，拋出 HTTPError 以便重試或觸發自癒
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            # Look for the table. Stockzoa's main table is usually the first one or has a header 'Top investors'
            table = soup.find('table')
            
            if not table:
                logger.warning(f"{ticker}: No table found on page.")
                return pd.DataFrame()
            
            rows = table.find_all('tr')
            logger.info(f"{ticker}: Found {len(rows)} rows in table.")
            
            extracted_data = []
            
            # Helper to parse numbers like "1.4B", "$ 388B", "2%"
            def parse_val(s):
                if not s: return 0
                s = s.replace(',', '').replace('$', '').replace('%', '').replace('+', '').strip()
                
                multiplier = 1
                if 'B' in s:
                    multiplier = 1000000000
                    s = s.replace('B', '')
                elif 'M' in s:
                    multiplier = 1000000
                    s = s.replace('M', '')
                elif 'K' in s:
                    multiplier = 1000
                    s = s.replace('K', '')
                
                try:
                    return float(s) * multiplier
                except:
                    return 0

            for row in rows[1:]: # Skip header
                cols = row.find_all('td')
                if len(cols) >= 5:
                    owner = cols[0].get_text(strip=True).replace('\xa0', ' ')
                    shares_str = cols[1].get_text(strip=True).replace('\xa0', ' ')
                    value_str = cols[2].get_text(strip=True).replace('\xa0', ' ')
                    change_pct_str = cols[3].get_text(strip=True).replace('\xa0', ' ')
                    date_str = cols[4].get_text(strip=True).replace('\xa0', ' ')
                    
                    curr_sh = int(parse_val(shares_str))
                    chg_pct = parse_val(change_pct_str) / 100.0
                    extracted_data.append({
                        'holder_name': owner,
                        'date_str': date_str,
                        'shares': curr_sh,
                        'value_usd': int(parse_val(value_str)),
                        'change_shares': self.compute_change_shares(curr_sh, change_pct=chg_pct),
                        'change_pct': chg_pct,
                        'pct_out': 0
                    })
            
            if not extracted_data:
                logger.warning(f"{ticker}: No data parsed.")
                return pd.DataFrame()
                
            df = pd.DataFrame(extracted_data)
            # 防禦 NaN 序列化問題
            df = df.where(pd.notnull(df), None)
            logger.info(f"{ticker}: Successfully extracted {len(df)} holders.")
            return df

        except requests.exceptions.HTTPError as http_err:
            logger.error(f"{ticker}: HTTP 錯誤 (已重試 3 次失敗): {http_err}")
            raise RuntimeError(f"{ticker} HTTP 錯誤，觸發 Scheduler 自癒重試: {http_err}") from http_err
        except requests.exceptions.RequestException as req_err:
            logger.error(f"{ticker}: 網路連線異常 (已重試 3 次失敗): {req_err}")
            raise RuntimeError(f"{ticker} 網路連線異常: {req_err}") from req_err
        except Exception as e:
            logger.error(f"{ticker}: Scraper error: {e}")
            raise

    def get_latest_holders(self, ticker: str, top_n: int = 15) -> pd.DataFrame:
        """
        Query the database for the latest institutional holder data for a given ticker.
        """
        query = """
        SELECT holder_name, date, fetch_date, shares, pct_out, value_usd, change_shares, change_pct 
        FROM stock_investor_us 
        WHERE ticker = :ticker 
        AND date = (SELECT MAX(date) FROM stock_investor_us WHERE ticker = :ticker)
        ORDER BY shares DESC 
        LIMIT :limit
        """
        try:
            with self.sql_op.engine.connect() as conn:
                df = pd.read_sql(text(query), conn, params={"ticker": ticker.upper(), "limit": top_n})
                return df
        except Exception as e:
            logger.error(f"Error fetching latest holders for {ticker}: {e}")
            return pd.DataFrame()

    def update_investor_db(self, tickers: list):
        """Main entry point to update DB for a list of tickers"""
        self.init_db()
        
        for ticker in tickers:
            df = self.fetch_institutional_holders(ticker)
            if df.empty:
                continue
                
            df['ticker'] = ticker.upper()

            # Enrich pct_out using yfinance shares_outstanding, with fallback estimation
            shares_outstanding = self.get_shares_outstanding(ticker)
            if shares_outstanding > 0:
                df['pct_out'] = df['shares'] / shares_outstanding
                logger.info(f"{ticker}: pct_out computed from yfinance shares_outstanding {shares_outstanding:,}.")
            else:
                # Fallback: estimate denominator from value_usd / implied_price
                est_shares = self.estimate_shares_outstanding_from_data(df)
                if est_shares > 0:
                    df['pct_out'] = df['shares'] / est_shares
                    logger.info(f"{ticker}: pct_out computed from estimated shares_outstanding {est_shares:,}.")
                else:
                    logger.warning(f"{ticker}: pct_out will be 0 — no shares_outstanding data available.")

            def format_date(d_str):
                # Handle formats like "Dec 2024", "Sep 2024"
                try:
                    # Try current date if parsing fails
                    dt = datetime.strptime(d_str, '%b %Y')
                    # Set to last day of month approximately or leave as 1st
                    return dt.strftime('%Y-%m-%d')
                except:
                    return datetime.now().strftime('%Y-%m-%d')
            
            df['date'] = df['date_str'].apply(format_date)
            df['fetch_date'] = datetime.now().strftime('%Y-%m-%d')
            
            try:
                with self.sql_op.engine.connect() as conn:
                    # 先由資料庫查詢同機構前期快照 shares，將前期精確差值寫入 change_shares
                    prev_map = {}
                    min_curr_date = str(df['date'].min())
                    prev_rows = conn.execute(
                        text("""
                            SELECT holder_name, shares
                            FROM stock_investor_us s1
                            WHERE ticker = :ticker
                              AND date = (
                                  SELECT MAX(s2.date)
                                  FROM stock_investor_us s2
                                  WHERE s2.ticker = :ticker
                                    AND s2.holder_name = s1.holder_name
                                    AND s2.date < :curr_date
                              )
                        """),
                        {"ticker": df['ticker'].iloc[0], "curr_date": min_curr_date},
                    ).fetchall()
                    for p_holder, p_shares in prev_rows:
                        if p_holder is not None and p_shares is not None:
                            prev_map[str(p_holder).strip()] = int(p_shares)

                    for _, row in df.iterrows():
                        holder_key = str(row['holder_name']).strip()
                        curr_sh = int(row['shares']) if not pd.isna(row['shares']) else None
                        chg_pct = None if pd.isna(row['change_pct']) else float(row['change_pct'])
                        computed_chg = self.compute_change_shares(
                            curr_shares=curr_sh,
                            prev_shares=prev_map.get(holder_key),
                            change_pct=chg_pct,
                        )
                        upsert_sql = """
                        INSERT INTO stock_investor_us 
                        (ticker, date, fetch_date, holder_name, shares, pct_out, value_usd, change_shares, change_pct)
                        VALUES (:ticker, :date, :fetch_date, :holder_name, :shares, :pct_out, :value_usd, :change_shares, :change_pct)
                        ON DUPLICATE KEY UPDATE 
                        fetch_date = VALUES(fetch_date),
                        shares = VALUES(shares),
                        pct_out = VALUES(pct_out),
                        value_usd = VALUES(value_usd),
                        change_shares = VALUES(change_shares),
                        change_pct = VALUES(change_pct);
                        """
                        conn.execute(text(upsert_sql), {
                            "ticker": row['ticker'],
                            "date": row['date'],
                            "fetch_date": row['fetch_date'],
                            "holder_name": row['holder_name'],
                            "shares": curr_sh,
                            "pct_out": None if pd.isna(row['pct_out']) else float(row['pct_out']),
                            "value_usd": row['value_usd'],
                            "change_shares": computed_chg,
                            "change_pct": chg_pct
                        })
                    conn.commit()
                logger.info(f"{ticker}: Updated DB with {len(df)} rows.")
            except Exception as e:
                logger.error("%s: DB Error: %s", ticker, redact_error_summary(e))
            
            time.sleep(2)

    @staticmethod
    def _normalize_holder_key(name: Optional[str]) -> str:
        """將機構名稱去除 (CIK ...) 標註與非英數符號，供跨表精確比對。"""
        text_val = re.sub(r"\(CIK\s*\d+\)", "", str(name or ""), flags=re.IGNORECASE)
        return re.sub(r"[^a-z0-9]", "", text_val.lower())

    @classmethod
    def _load_sec_13f_change_map(cls, conn, ticker: Optional[str] = None) -> dict:
        """由 sec_13f_holdings 與 sec_filing_index 建立 (ticker, period_ym, holder_key) -> shares_change 映射。"""
        mapping: dict = {}
        try:
            sql = """
                SELECT UPPER(h.ticker), DATE_FORMAT(h.period_of_report, '%Y-%m'), fi.company_name, h.shares_change
                FROM sec_13f_holdings h
                JOIN sec_filing_index fi ON h.filing_id = fi.id
                WHERE h.shares_change IS NOT NULL
                  AND h.ticker IS NOT NULL
            """
            params = {}
            if ticker:
                sql += " AND UPPER(h.ticker) = :ticker"
                params["ticker"] = validate_ticker_symbol(ticker)
            rows = conn.execute(text(sql), params).fetchall()
            for tkr, ym, comp_name, chg in rows:
                norm_k = cls._normalize_holder_key(comp_name)
                if tkr and ym and norm_k and chg is not None:
                    mapping[(str(tkr).upper(), str(ym), norm_k)] = int(chg)
        except Exception as exc:
            logger.warning("[US Chips] 載入 SEC 13F 輔助對照表略過: %s", redact_error_summary(exc))
        return mapping

    def backfill_change_shares(self, tickers: Optional[list[str]] = None) -> dict:
        """
        冪等回補 stock_investor_us.change_shares：
        依序採用 (1) 同機構前期快照 shares 差值、(2) SEC 13F 機構變動股數、
        (3) 合理區間 change_pct 代數反推；皆無法確認時寫入 SQL NULL。
        """
        self.init_db()
        clean_tickers = []
        if tickers:
            for t in tickers:
                clean_tickers.append(validate_ticker_symbol(t))

        base_sql = """
            SELECT id, UPPER(ticker) AS ticker, date, holder_name, shares, change_shares, change_pct
            FROM stock_investor_us
        """
        params: dict = {}
        if clean_tickers:
            placeholders = ", ".join(f":t{i}" for i in range(len(clean_tickers)))
            for i, sym in enumerate(clean_tickers):
                params[f"t{i}"] = sym
            base_sql += f" WHERE UPPER(ticker) IN ({placeholders})"
        base_sql += " ORDER BY UPPER(ticker) ASC, holder_name ASC, date ASC, id ASC"

        with self.sql_op.engine.begin() as conn:
            rows = conn.execute(text(base_sql), params).fetchall()
            sec_map = self._load_sec_13f_change_map(conn, clean_tickers[0] if len(clean_tickers) == 1 else None)

            prev_tracker: dict = {}
            updates: list = []
            stats = {
                "scanned": 0,
                "updated": 0,
                "exact_delta": 0,
                "sec_13f": 0,
                "pct_backcalc": 0,
                "null_unknown": 0,
            }

            for row_id, sym, row_date, holder_name, shares, db_chg, chg_pct in rows:
                stats["scanned"] += 1
                holder_str = str(holder_name or "").strip()
                track_key = (str(sym or "").upper(), holder_str)
                curr_sh = int(shares) if shares is not None else None
                curr_pct = float(chg_pct) if chg_pct is not None else None

                prev_info = prev_tracker.get(track_key)
                prev_sh = None
                if prev_info is not None and row_date is not None and prev_info[0] is not None and row_date > prev_info[0]:
                    prev_sh = prev_info[1]

                sec_chg = None
                if prev_sh is None and row_date is not None:
                    ym = row_date.strftime("%Y-%m") if hasattr(row_date, "strftime") else str(row_date)[:7]
                    sec_chg = sec_map.get((track_key[0], ym, self._normalize_holder_key(holder_str)))

                new_chg = self.compute_change_shares(
                    curr_shares=curr_sh,
                    prev_shares=prev_sh,
                    sec_13f_change=sec_chg,
                    change_pct=curr_pct,
                )

                if prev_sh is not None and new_chg is not None:
                    stats["exact_delta"] += 1
                elif sec_chg is not None and new_chg is not None:
                    stats["sec_13f"] += 1
                elif new_chg is not None:
                    stats["pct_backcalc"] += 1
                else:
                    stats["null_unknown"] += 1

                if curr_sh is not None and row_date is not None:
                    prev_tracker[track_key] = (row_date, curr_sh)

                existing_norm = int(db_chg) if db_chg is not None else None
                if existing_norm != new_chg:
                    updates.append({"row_id": int(row_id), "chg": new_chg})

            if updates:
                update_sql = text("UPDATE stock_investor_us SET change_shares = :chg WHERE id = :row_id")
                chunk_size = 500
                for idx in range(0, len(updates), chunk_size):
                    conn.execute(update_sql, updates[idx:idx + chunk_size])
                stats["updated"] = len(updates)

        return stats

if __name__ == "__main__":
    manager = USStockInvestorManager()
    
    import sys
    args = sys.argv[1:]
    if not args:
        test_tickers = ['AAPL', 'NVDA', 'TSLA']
    else:
        test_tickers = args
        
    logger.info(f"Starting US investor data fetch for: {test_tickers}")
    manager.update_investor_db(test_tickers)
    logger.info("Done.")
