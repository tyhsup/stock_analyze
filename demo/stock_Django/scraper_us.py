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

def scrape_us_financials(symbol, cik):
    """
    從 SEC EDGAR API 抓取財報數據 (Fact API)
    CIK 必須是 10 位數
    """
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
            
        all_items = []
        us_gaap = data['facts']['us-gaap']
        
        for concept,ConceptData in us_gaap.items():
            # 每個 concept 下有多個單位的數據 (通常是 USD)
            units = ConceptData.get('units', {})
            for unit, values in units.items():
                for entry in values:
                    # 過濾出年度 (10-K) 或季度 (10-Q) 資料
                    form = entry.get('form')
                    if form not in ['10-K', '10-Q']:
                        continue
                        
                    year = entry.get('fy')
                    quarter_val = entry.get('fp') # Q1, Q2, Q3, FY
                    if not year or not quarter_val:
                        continue
                    
                    # 轉換 FY 為第 4 季，並防禦非標準 fp 值 (例如 CY / None)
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
                    
                    # 判斷財報類型 (更完善的映射)
                    concept_low = concept.lower()
                    if any(x in concept_low for x in ['asset', 'liabilit', 'equity', 'inventory', 'receivable', 'payable', 'cash', 'debt']):
                        # 注意：Cash 可能出現在 CF 或 BS，若有 'flow' 或 'operating' 之類則為 CF
                        if any(x in concept_low for x in ['cashflow', 'cashflows', 'operatingactivities', 'investingactivities', 'financingactivities']):
                            stmt_type = 'CF'
                        else:
                            stmt_type = 'BS'
                    elif any(x in concept_low for x in ['revenue', 'income', 'expense', 'profit', 'margin', 'tax', 'earnings']):
                        stmt_type = 'IS'
                    else:
                        stmt_type = 'IS' # 預設依然是 IS
                        
                    all_items.append({
                        'symbol': symbol,
                        'year': year,
                        'quarter': quarter,
                        'statement_type': stmt_type,
                        'item_name': concept, # 使用 XBRL tag 作為名稱
                        'amount': entry['val']
                    })
                    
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
