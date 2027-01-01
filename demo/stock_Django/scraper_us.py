import os
import pandas as pd
import time
from .scraper_utils import get_random_ua, smart_delay
from .mySQL_OP import OP_Fun
import logging

try:
    from .http_security import safe_http_get
except (ImportError, ValueError):
    from stock_Django.http_security import safe_http_get

logger = logging.getLogger(__name__)

# SEC 要求 User-Agent 必須包含聯絡資訊，優先讀取環境變數
_SEC_UA = os.getenv("SEC_USER_AGENT", "StockAnalysisApp/1.0 (admin@stockanalysis.local)").strip()
SEC_HEADERS = {
    "User-Agent": _SEC_UA,
    "Accept-Encoding": "gzip, deflate",
    "Host": "data.sec.gov"
}


def classify_us_asset_type(symbol: str, name: str = "") -> str:
    """依 SEC Ticker 與名稱規則分類美股資產型態，隔離權證、單位與衍生代碼。"""
    sym = str(symbol or "").strip().upper()
    nm = str(name or "").strip().upper()

    if not sym:
        return "other"
    if sym.endswith(("-WT", ".WT", "/WT")) or "WARRANT" in nm:
        return "warrant"
    if sym.endswith(("-UN", ".UN", "/UN")) or "UNITS" in nm:
        return "unit"
    if sym.endswith(("-RI", ".RI", "/RI")):
        return "right"
    if "-P" in sym or ".P" in sym:
        return "preferred"

    if len(sym) == 5 and sym.isalpha():
        last_ch = sym[-1]
        if last_ch == "W":
            return "warrant"
        if last_ch == "U":
            return "unit"
        if last_ch == "R":
            return "right"
        if last_ch == "F":
            return "otc_foreign"
        if last_ch == "Y":
            return "otc_adr"

    return "stock"


def get_us_stock_list():
    """從 SEC 獲取 Ticker to CIK 映射並分類為正規股與衍生性標的。"""
    url = "https://www.sec.gov/files/company_tickers.json"
    headers = {"User-Agent": _SEC_UA}

    res = safe_http_get(url, headers=headers, timeout=(5, 20))
    res.raise_for_status()
    data = res.json()

    # 轉換成 DataFrame
    df = pd.DataFrame.from_dict(data, orient='index')
    df.rename(columns={'ticker': 'symbol', 'title': 'name', 'cik_str': 'cik'}, inplace=True)
    df['symbol'] = df['symbol'].astype(str).str.strip().str.upper()
    df['name'] = df['name'].astype(str).str.strip().str[:100]

    # CIK 必須補滿 10 位數
    df['cik'] = df['cik'].astype(str).str.zfill(10)
    df['market'] = 'US'
    df['asset_type'] = [
        classify_us_asset_type(sym, nm)
        for sym, nm in zip(df['symbol'], df['name'])
    ]
    df['status'] = 'active'
    df = df.drop_duplicates(subset=['symbol'], keep='first').reset_index(drop=True)
    return df

def _infer_sec_statement_type(concept: str) -> str:
    """依 XBRL concept 名稱推論所屬三大財報類型 (IS / BS / CF)。"""
    concept_low = str(concept or "").lower()
    if any(x in concept_low for x in ['asset', 'liabilit', 'equity', 'inventory', 'receivable', 'payable', 'cash', 'debt']):
        if any(x in concept_low for x in ['cashflow', 'cashflows', 'operatingactivities', 'investingactivities', 'financingactivities']):
            return 'CF'
        return 'BS'
    if any(x in concept_low for x in ['revenue', 'income', 'expense', 'profit', 'margin', 'tax', 'earnings']):
        return 'IS'
    return 'IS'


def _parse_sec_iso_date(date_str):
    from datetime import datetime
    if not date_str:
        return None
    try:
        return datetime.strptime(str(date_str).strip()[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def scrape_us_financials(symbol, cik):
    """
    從 SEC EDGAR CompanyFacts API 抓取美股財報原始數據，進行單位白名單過濾與
    QTD/YTD 申報排序去重（確保保留最新單季／最新申報版本）。
    """
    import math
    VALID_SEC_UNITS = {'USD', 'shares', 'USD/shares'}
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

    try:
        res = safe_http_get(url, headers=SEC_HEADERS, timeout=(5, 25))
        if res.status_code != 200:
            print(f"DEBUG: SEC API Error {res.status_code} for {symbol}")
            return pd.DataFrame()

        data = res.json()

        # US GAAP 數據通常在 facts['us-gaap'] 下
        if 'us-gaap' not in data.get('facts', {}):
            return pd.DataFrame()

        best_entries = {}
        us_gaap = data['facts']['us-gaap']

        for concept, concept_data in us_gaap.items():
            units = (concept_data or {}).get('units', {}) or {}
            stmt_type = _infer_sec_statement_type(concept)

            for unit, values in units.items():
                if unit not in VALID_SEC_UNITS:
                    continue
                unit_rank = 2 if unit == 'USD' else (1 if unit == 'USD/shares' else 0)

                for entry in (values or []):
                    form = str(entry.get('form') or '').strip().upper()
                    if form not in ('10-K', '10-K/A', '10-Q', '10-Q/A'):
                        continue

                    year_raw = entry.get('fy')
                    quarter_val = entry.get('fp')
                    if not year_raw or not quarter_val:
                        continue
                    try:
                        year = int(year_raw)
                    except (TypeError, ValueError):
                        continue

                    q_str = str(quarter_val).strip().upper()
                    if q_str == 'FY':
                        quarter = 4
                    elif len(q_str) == 2 and q_str.startswith('Q') and q_str[1].isdigit():
                        quarter = int(q_str[1])
                    else:
                        continue

                    val = entry.get('val')
                    if val is None or isinstance(val, bool):
                        continue
                    try:
                        f_val = float(val)
                        if not math.isfinite(f_val):
                            continue
                    except (TypeError, ValueError):
                        continue

                    start_str = str(entry.get('start') or '').strip()[:10]
                    end_str = str(entry.get('end') or '').strip()[:10]
                    filed_str = str(entry.get('filed') or '').strip()[:10]
                    frame_str = str(entry.get('frame') or '').strip()

                    start_dt = _parse_sec_iso_date(start_str)
                    end_dt = _parse_sec_iso_date(end_str)
                    is_annual_form = form.startswith('10-K')

                    if start_dt and end_dt:
                        duration_days = (end_dt - start_dt).days
                        if is_annual_form:
                            duration_rank = 2 if duration_days >= 300 else 0
                        else:
                            duration_rank = 2 if 70 <= duration_days <= 115 else 0
                    else:
                        # 資產負債表等存量項目僅有單一時點 end
                        duration_rank = 1

                    end_year_match = 1 if (end_dt is not None and abs(end_dt.year - year) <= 1) else 0
                    has_frame = 1 if frame_str else 0
                    is_amended = 1 if form.endswith('/A') else 0

                    score = (end_year_match, duration_rank, has_frame, end_str, filed_str, is_amended, unit_rank)
                    dedup_key = (symbol, year, quarter, stmt_type, concept)

                    prev = best_entries.get(dedup_key)
                    if prev is None or score > prev[0]:
                        best_entries[dedup_key] = (score, f_val)

        all_items = [
            {
                'symbol': key[0],
                'year': key[1],
                'quarter': key[2],
                'statement_type': key[3],
                'item_name': key[4],
                'amount': val,
            }
            for key, (_, val) in best_entries.items()
        ]
        return pd.DataFrame(all_items)
    except Exception as e:
        logger.error(f"Error scraping SEC data for {symbol}: {e}")
        return pd.DataFrame()

if __name__ == "__main__":
    op = OP_Fun()
    
    # 1. 獲取並更新所有 US 股票基本資訊
    print("Fetching ALL US stock tickers from SEC...")
    us_stocks = get_us_stock_list()
    if not us_stocks.empty:
        op.upsert_stocks_info(us_stocks, market='us')
        print(f"Updated {len(us_stocks)} US stock metadata entries.")
    
    # 2. 自動化抓取所有股票的財報 (最近 5 年)
    # 為了演示，我們這裡抓取前 10 支股票作為範例，實務上可移除 .head(10)
    target_stocks = us_stocks.head(10)
    print(f"Starting batch population for {len(target_stocks)} US stocks...")
    
    current_year = 2024
    start_year = current_year - 5
    
    success_count = 0
    for idx, row in target_stocks.iterrows():
        symbol = row['symbol']
        cik = row['cik']
        
        print(f"[{idx+1}/{len(target_stocks)}] Scraping {symbol} (CIK: {cik})...")
        
        # SEC Limit: 10 requests per second
        time.sleep(0.15) 
        
        df = scrape_us_financials(symbol, cik)
        if not df.empty:
            # 過濾最近 5 年
            df_filtered = df[df['year'] >= start_year]
            if not df_filtered.empty:
                op.bulk_upsert_raw_financials(df_filtered, market='us')
                print(f"  -> Uploaded {len(df_filtered)} items.")
                success_count += 1
            else:
                print(f"  -> No data in last 5 years.")
        else:
            print(f"  -> Failed to fetch data.")
            
    print(f"US Data Population complete. Successfully processed {success_count} stocks.")
