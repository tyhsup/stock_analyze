import os
import sys
import json
import time
import random
import logging
import subprocess
from pathlib import Path
from datetime import datetime, timedelta, date
from typing import List, Dict, Any, Optional
import requests
import urllib3
from django.db import connection, transaction

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

# 取得專案根目錄 (e:\Infinity\mydjango)
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# 定義 CLI 工具路徑 (僅於本機 Windows 備援使用；容器內優先走官方 JSON REST API)
TWSE_CLI_PATH = BASE_DIR / "twse-cli-v2" / "bin" / "twse-cli.exe"
TPEX_CLI_PATH = BASE_DIR / "tpex-cli" / "bin" / "tpex-pp-cli.exe"

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/124.0.0.0 Safari/537.36",
]


def parse_roc_date(roc_date_str: Any) -> Optional[str]:
    """
    解析民國年字串 (如 1150818 或 115/08/18) 轉為西元 YYYY-MM-DD。
    防禦 6 碼與 7 碼民國年。
    """
    if not roc_date_str:
        return None
    s = str(roc_date_str).strip().replace('/', '').replace('-', '')
    if not s.isdigit():
        return None
    
    try:
        if len(s) == 7:
            year = int(s[:3]) + 1911
            month = int(s[3:5])
            day = int(s[5:])
        elif len(s) == 6:
            year = int(s[:2]) + 1911
            month = int(s[2:4])
            day = int(s[4:])
        else:
            return None
        return f"{year:04d}-{month:02d}-{day:02d}"
    except (ValueError, IndexError):
        return None


def clean_numeric(value: Any, default: float = 0.0) -> float:
    """
    清理可能帶有逗號、空字串、橫線或無效字元的數值，安全轉為 float。
    """
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    
    s = str(value).strip().replace(',', '').replace('%', '').replace('+', '')
    if not s or s in ('--', 'N/A', 'NaN', 'null', 'None'):
        return default
    try:
        return float(s)
    except ValueError:
        return default


def get_latest_market_date() -> str:
    """
    從 stock_investor_tw 或 stock_investor 取得最新交易日期；
    若查無紀錄則回退至今日日期 (YYYY-MM-DD)。
    """
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT MAX(date) FROM stock_investor_tw WHERE date >= '1990-01-01'")
            row = cursor.fetchone()
            if not row or not row[0]:
                cursor.execute("SELECT MAX(date) FROM stock_investor WHERE date >= '1990-01-01'")
                row = cursor.fetchone()
            if row and row[0]:
                d = row[0]
                return d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d).replace('/', '-')
    except Exception as e:
        logger.warning(f"無法從法人表取得最新日期: {e}")
    return datetime.now().strftime('%Y-%m-%d')


def fetch_twse_margin_api(target_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    透過證交所官方 MI_MARGN JSON REST API 直接擷取集中市場 (上市) 全體股票融資融券餘額。
    免除 Windows .exe 依賴，支援 Linux 容器與指定歷史日期補齊。

    Args:
        target_date: YYYY-MM-DD 格式日期，預設為最新交易日。

    Returns:
        List[Dict[str, Any]]: 標準化之 stock_margin_balance 欄位字典陣列。
    """
    date_str = (target_date or get_latest_market_date()).strip().replace("/", "-")
    compact_date = date_str.replace("-", "")
    url = f"https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?date={compact_date}&selectType=ALL&response=json"
    headers = {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "application/json, text/javascript, */*; q=0.01",
    }

    try:
        resp = requests.get(url, headers=headers, timeout=20)
        if resp.status_code != 200:
            logger.warning(f"TWSE MI_MARGN HTTP 狀態非 200 ({resp.status_code}) for {date_str}")
            return []
        payload = resp.json()
        if not isinstance(payload, dict):
            return []
        stat = str(payload.get("stat", "")).strip()
        tables = payload.get("tables")
        if "OK" not in stat.upper() or not isinstance(tables, list) or len(tables) == 0:
            logger.info(f"TWSE MI_MARGN {date_str} 無融資融券資料 (stat={stat})。")
            return []

        stock_table = None
        for tb in tables:
            if not isinstance(tb, dict):
                continue
            fields = [str(f).strip() for f in (tb.get("fields") or [])]
            data_rows = tb.get("data") or []
            if len(fields) >= 13 and len(data_rows) > 10:
                stock_table = tb
                break
        if stock_table is None:
            logger.warning(f"TWSE MI_MARGN {date_str} 未找到個股明細表格，安全略過。")
            return []

        parsed_list: List[Dict[str, Any]] = []
        for row in (stock_table.get("data") or []):
            if not isinstance(row, (list, tuple)) or len(row) < 13:
                continue
            symbol = str(row[0]).strip()
            if not symbol or not symbol[0].isalnum():
                continue

            # TWSE MI_MARGN 個股明細標準順序：
            # 0:代號, 1:名稱, 2:融資買進, 3:融資賣出, 4:現金償還, 5:融資前日餘額, 6:融資今日餘額, 7:融資次一營業日限額
            # 8:融券買進(回補), 9:融券賣出, 10:現券償還, 11:融券前日餘額, 12:融券今日餘額, 13:融券次一營業日限額
            m_buy = clean_numeric(row[2])
            m_sell = clean_numeric(row[3])
            m_bal = clean_numeric(row[6])
            m_lim = clean_numeric(row[7]) if len(row) > 7 else 0.0

            s_cov = clean_numeric(row[8])
            s_sale = clean_numeric(row[9])
            s_bal = clean_numeric(row[12])
            s_lim = clean_numeric(row[13]) if len(row) > 13 else 0.0

            m_util = round((m_bal / m_lim) * 100.0, 4) if m_lim > 0 else 0.0
            s_util = round((s_bal / s_lim) * 100.0, 4) if s_lim > 0 else 0.0

            parsed_list.append({
                "date": date_str,
                "number": symbol,
                "margin_purchase": m_buy,
                "margin_sales": m_sell,
                "margin_balance": m_bal,
                "short_sale": s_sale,
                "short_covering": s_cov,
                "short_balance": s_bal,
                "margin_utilization_rate": min(m_util, 9999.9999),
                "short_utilization_rate": min(s_util, 9999.9999),
            })

        logger.info(f"[REST API] TWSE 成功解析 {len(parsed_list)} 筆上市融資融券資料 (日期: {date_str})。")
        return parsed_list
    except Exception as e:
        logger.warning(f"fetch_twse_margin_api 發生例外 ({date_str}): {e}")
        return []


def fetch_tpex_margin_api(target_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    透過櫃買中心官方 JSON REST API 直接擷取上櫃全體股票融資融券餘額。
    """
    date_str = (target_date or get_latest_market_date()).strip().replace("/", "-")
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        return []

    roc_date = f"{dt.year - 1911}/{dt.strftime('%m/%d')}"
    url = f"https://www.tpex.org.tw/www/zh-tw/margin/balance?date={roc_date}&response=json"
    headers = {
        "User-Agent": random.choice(USER_AGENTS),
        "Referer": "https://www.tpex.org.tw/zh-tw/mainboard/trading/margin-trading/transactions.html",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=20, verify=False)
        if resp.status_code != 200:
            logger.warning(f"TPEx margin API HTTP 狀態非 200 ({resp.status_code}) for {date_str}")
            return []
        payload = resp.json()
        tables = payload.get("tables") if isinstance(payload, dict) else None
        if not isinstance(tables, list) or not tables or not isinstance(tables[0], dict):
            return []
        rows = tables[0].get("data") or []
        if not rows:
            logger.info(f"TPEx margin API {date_str} 尚無資料。")
            return []

        parsed_list: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 17:
                continue
            symbol = str(row[0]).strip()
            if not symbol or not symbol[0].isalnum():
                continue
            parsed_list.append({
                "date": date_str,
                "number": symbol,
                "margin_purchase": clean_numeric(row[3]),
                "margin_sales": clean_numeric(row[4]),
                "margin_balance": clean_numeric(row[6]),
                "short_covering": clean_numeric(row[11]),
                "short_sale": clean_numeric(row[12]),
                "short_balance": clean_numeric(row[14]),
                "margin_utilization_rate": min(clean_numeric(row[8]), 9999.9999),
                "short_utilization_rate": min(clean_numeric(row[16]), 9999.9999),
            })
        logger.info(f"[REST API] TPEx 成功解析 {len(parsed_list)} 筆上櫃融資融券資料 (日期: {date_str})。")
        return parsed_list
    except Exception as e:
        logger.warning(f"fetch_tpex_margin_api 發生例外 ({date_str}): {e}")
        return []


def fetch_twse_margin(target_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    優先透過證交所官方 JSON REST API 抓取上市融資融券；若無結果且本機存在 twse-cli.exe 則備援呼叫 CLI。
    """
    api_rows = fetch_twse_margin_api(target_date=target_date)
    if api_rows:
        return api_rows

    if not TWSE_CLI_PATH.exists():
        logger.info("TWSE REST API 未取得當日資料（可能尚未公布或休市），且環境無 twse-cli.exe，結束本次擷取。")
        return []

    date_str = target_date or get_latest_market_date()
    cmd = [str(TWSE_CLI_PATH), "exchange-report", "list-exchangereport-12", "--agent"]
    
    logger.info(f"執行 TWSE 融資融券 CLI: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=60,
            cwd=str(BASE_DIR)
        )
        if result.returncode != 0:
            logger.error(f"TWSE CLI 執行失敗 (code {result.returncode}): {result.stderr}")
            return []
        
        stdout_clean = result.stdout.strip()
        if not stdout_clean:
            logger.warning("TWSE CLI 回傳空內容。")
            return []
        
        raw_data = json.loads(stdout_clean)
        # 支援 list、results、data、records
        if isinstance(raw_data, list):
            records = raw_data
        elif isinstance(raw_data, dict):
            records = raw_data.get('results', raw_data.get('data', raw_data.get('records', [])))
        else:
            records = []
        
        parsed_list = []
        for item in records:
            if not isinstance(item, dict):
                continue
            
            # TWSE JSON 支援 Key matching 與 Index-based fallback
            vals = list(item.values())
            keys = list(item.keys())
            
            # 取得股票代號 (通常為第 0 個欄位)
            symbol = str(vals[0] if len(vals) > 0 else '').strip()
            if not symbol or not symbol[0].isalnum():
                continue
            
            # 根據 TWSE list-exchangereport-12 欄位固定順序映射：
            # 0: 代號, 1: 名稱, 2: 融券今日餘額, 3: 融券前日餘額, 4: 融券現券償還, 5: 融券買進, 6: 融券賣出, 7: 融券限額
            # 8: 融資今日餘額, 9: 融資前日餘額, 10: 融資現金償還, 11: 融資買進, 12: 融資賣出, 13: 融資限額
            short_balance = clean_numeric(vals[2] if len(vals) > 2 else 0)
            short_covering = clean_numeric(vals[5] if len(vals) > 5 else 0)
            short_sale = clean_numeric(vals[6] if len(vals) > 6 else 0)
            margin_balance = clean_numeric(vals[8] if len(vals) > 8 else 0)
            margin_purchase = clean_numeric(vals[11] if len(vals) > 11 else 0)
            margin_sales = clean_numeric(vals[12] if len(vals) > 12 else 0)
            
            parsed_list.append({
                'date': date_str,
                'number': symbol,
                'margin_purchase': margin_purchase,
                'margin_sales': margin_sales,
                'margin_balance': margin_balance,
                'short_sale': short_sale,
                'short_covering': short_covering,
                'short_balance': short_balance,
                'margin_utilization_rate': 0.0,
                'short_utilization_rate': 0.0
            })
        
        logger.info(f"TWSE 成功解析 {len(parsed_list)} 筆上市融資融券資料 (日期: {date_str})。")
        return parsed_list
    except subprocess.TimeoutExpired:
        logger.error("TWSE CLI 執行逾時 (60s)。")
        return []
    except Exception as e:
        logger.error(f"fetch_twse_margin 發生例外: {e}")
        return []


def fetch_tpex_margin(target_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    優先透過櫃買中心官方 JSON REST API 抓取上櫃融資融券；若無結果且本機存在 tpex-pp-cli.exe 則備援呼叫 CLI。
    """
    api_rows = fetch_tpex_margin_api(target_date=target_date)
    if api_rows:
        return api_rows

    if not TPEX_CLI_PATH.exists():
        logger.info("TPEx REST API 未取得當日資料（可能尚未公布或休市），且環境無 tpex-pp-cli.exe，結束本次擷取。")
        return []

    cmd = [str(TPEX_CLI_PATH), "tpex-mainboard-margin-balance", "--agent"]
    logger.info(f"執行 TPEx 融資融券 CLI: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=60,
            cwd=str(BASE_DIR)
        )
        if result.returncode != 0:
            logger.error(f"TPEx CLI 執行失敗 (code {result.returncode}): {result.stderr}")
            return []
        
        stdout_clean = result.stdout.strip()
        if not stdout_clean:
            logger.warning("TPEx CLI 回傳空內容。")
            return []
        
        raw_data = json.loads(stdout_clean)
        if isinstance(raw_data, list):
            records = raw_data
        elif isinstance(raw_data, dict):
            records = raw_data.get('results', raw_data.get('data', raw_data.get('records', [])))
        else:
            records = []
        
        fallback_date = get_latest_market_date()
        parsed_list = []
        for item in records:
            if not isinstance(item, dict):
                continue
            
            symbol = str(item.get("SecuritiesCompanyCode", "")).strip()
            if not symbol or not symbol[0].isalnum():
                continue
            
            raw_roc_date = item.get("Date")
            date_str = parse_roc_date(raw_roc_date) or fallback_date
            
            margin_purchase = clean_numeric(item.get("MarginPurchase"))
            margin_sales = clean_numeric(item.get("MarginSales"))
            margin_balance = clean_numeric(item.get("MarginPurchaseBalance"))
            short_covering = clean_numeric(item.get("ShortConvering"))
            short_sale = clean_numeric(item.get("ShortSale"))
            short_balance = clean_numeric(item.get("ShortSaleBalance"))
            margin_util_rate = clean_numeric(item.get("MarginPurchaseUtilizationRate"))
            short_util_rate = clean_numeric(item.get("ShortSaleUtilizationRate"))
            
            parsed_list.append({
                'date': date_str,
                'number': symbol,
                'margin_purchase': margin_purchase,
                'margin_sales': margin_sales,
                'margin_balance': margin_balance,
                'short_sale': short_sale,
                'short_covering': short_covering,
                'short_balance': short_balance,
                'margin_utilization_rate': margin_util_rate,
                'short_utilization_rate': short_util_rate
            })
            
        logger.info(f"TPEx 成功解析 {len(parsed_list)} 筆上櫃融資融券資料。")
        return parsed_list
    except subprocess.TimeoutExpired:
        logger.error("TPEx CLI 執行逾時 (60s)。")
        return []
    except Exception as e:
        logger.error(f"fetch_tpex_margin 發生例外: {e}")
        return []


def save_margin_data_to_db(data_list: List[Dict[str, Any]], batch_size: int = 500) -> int:
    """
    將清洗後的融資融券資料批次寫入 MySQL stock_margin_balance 表，
    採用 INSERT ... ON DUPLICATE KEY UPDATE 保證冪等性 (Idempotency)。
    """
    if not data_list:
        logger.warning("無資料需要寫入資料庫。")
        return 0

    sql = """
        INSERT INTO stock_margin_balance (
            date, number, margin_purchase, margin_sales, margin_balance,
            short_sale, short_covering, short_balance,
            margin_utilization_rate, short_utilization_rate
        ) VALUES (
            %(date)s, %(number)s, %(margin_purchase)s, %(margin_sales)s, %(margin_balance)s,
            %(short_sale)s, %(short_covering)s, %(short_balance)s,
            %(margin_utilization_rate)s, %(short_utilization_rate)s
        )
        ON DUPLICATE KEY UPDATE
            margin_purchase = VALUES(margin_purchase),
            margin_sales = VALUES(margin_sales),
            margin_balance = VALUES(margin_balance),
            short_sale = VALUES(short_sale),
            short_covering = VALUES(short_covering),
            short_balance = VALUES(short_balance),
            margin_utilization_rate = VALUES(margin_utilization_rate),
            short_utilization_rate = VALUES(short_utilization_rate);
    """
    
    total_saved = 0
    with transaction.atomic():
        with connection.cursor() as cursor:
            for i in range(0, len(data_list), batch_size):
                chunk = data_list[i:i + batch_size]
                cursor.executemany(sql, chunk)
                total_saved += len(chunk)
            
    logger.info(f"成功批次儲存/更新 {total_saved} 筆融資融券資料至 stock_margin_balance。")
    return total_saved


def sync_all_margin_data(target_date: Optional[str] = None) -> Dict[str, int]:
    """
    同步全市場（上市 + 上櫃）指定交易日融資融券資料。
    """
    twse_data = fetch_twse_margin(target_date=target_date)
    tpex_data = fetch_tpex_margin(target_date=target_date)

    twse_saved = save_margin_data_to_db(twse_data) if twse_data else 0
    tpex_saved = save_margin_data_to_db(tpex_data) if tpex_data else 0

    return {
        'twse_count': twse_saved,
        'tpex_count': tpex_saved,
        'total_count': twse_saved + tpex_saved
    }


def sync_recent_margin_days(days_back: int = 12) -> Dict[str, int]:
    """
    增量檢查並補齊近 days_back 個交易日缺失之上市與上櫃融資融券資料（含 2-4 秒禮貌延遲）。

    Returns:
        Dict[str, int]: 累計補齊筆數統計。
    """
    days_back = max(1, min(int(days_back), 60))
    twse_total = 0
    tpex_total = 0

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT DISTINCT date
                FROM stock_investor_tw
                WHERE date >= '1990-01-01'
                ORDER BY date DESC
                LIMIT %s
                """,
                [days_back],
            )
            recent_dates = [
                r[0].strftime("%Y-%m-%d") if hasattr(r[0], "strftime") else str(r[0])
                for r in cursor.fetchall() if r[0]
            ]
    except Exception:
        recent_dates = []

    if not recent_dates:
        cur = date.today()
        while len(recent_dates) < days_back:
            if cur.weekday() < 5:
                recent_dates.append(cur.strftime("%Y-%m-%d"))
            cur -= timedelta(days=1)

    for d_str in sorted(recent_dates):
        need_twse = True
        need_tpex = True
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) FROM stock_margin_balance WHERE date = %s AND number = '2330'",
                    [d_str],
                )
                need_twse = (cursor.fetchone()[0] == 0)
                cursor.execute(
                    "SELECT COUNT(*) FROM stock_margin_balance WHERE date = %s AND number = '6488'",
                    [d_str],
                )
                need_tpex = (cursor.fetchone()[0] == 0)
        except Exception:
            pass

        if need_twse:
            rows_tw = fetch_twse_margin(target_date=d_str)
            if rows_tw:
                twse_total += save_margin_data_to_db(rows_tw)
            time.sleep(random.uniform(2.0, 4.0))

        if need_tpex:
            rows_tp = fetch_tpex_margin(target_date=d_str)
            if rows_tp:
                tpex_total += save_margin_data_to_db(rows_tp)
            time.sleep(random.uniform(2.0, 4.0))

    return {
        "twse_count": twse_total,
        "tpex_count": tpex_total,
        "total_count": twse_total + tpex_total,
    }
