import sys
import os
import csv
import re
import time
import random
import logging
from decimal import Decimal
from typing import Any, Dict, List, Optional
import requests
from stock_Django.http_security import safe_http_get, redact_error_summary
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, date
from sqlalchemy import text

# 確保能 import 到 django app
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from stock_Django import mySQL_OP
except ImportError:
    import mySQL_OP

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

class TDCCDistributionManager:
    def __init__(self):
        self.sql = mySQL_OP.OP_Fun()
        self.csv_url = "https://smart.tdcc.com.tw/opendata/getOD.ashx?id=1-5"
        # 建立臨時儲存路徑
        self.temp_csv_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 
            "temp_tdcc_distribution.csv"
        )
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
        }
        self.init_summary_table()

    def init_summary_table(self) -> None:
        """
        建立集保週歷史擴充摘要表 stock_tdcc_weekly_summary（零 ALTER 鎖表風險，並與既有 stock_shareholder_distribution 雙表相容）。
        """
        ddl = """
        CREATE TABLE IF NOT EXISTS `stock_tdcc_weekly_summary` (
            `date` DATE NOT NULL,
            `number` VARCHAR(20) NOT NULL,
            `large_400_pct` DECIMAL(8, 4) NOT NULL DEFAULT 0.0000 COMMENT '400張以上大戶持股比(%)',
            `large_1000_pct` DECIMAL(8, 4) NOT NULL DEFAULT 0.0000 COMMENT '1000張以上大戶持股比(%)',
            `small_10_pct` DECIMAL(8, 4) NOT NULL DEFAULT 0.0000 COMMENT '10張以下散戶持股比(%)',
            `small_20_pct` DECIMAL(8, 4) NOT NULL DEFAULT 0.0000 COMMENT '20張以下散戶持股比(%)',
            `total_shareholders` INT NOT NULL DEFAULT 0,
            `source` VARCHAR(30) NOT NULL DEFAULT 'tdcc_opendata',
            `updated_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            PRIMARY KEY (`date`, `number`),
            INDEX `idx_tdcc_num_date` (`number`, `date`)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
        try:
            with self.sql.engine.begin() as conn:
                conn.execute(text(ddl))
        except Exception as e:
            logger.error(f"初始化 stock_tdcc_weekly_summary 失敗: {e}")

    def download_csv(self) -> bool:
        """串流下載大型 CSV 檔案並存入本地，配合 SSL 容錯"""
        logger.info(f"開始下載集保所股權分散表 CSV...")
        try:
            response = safe_http_get(
                self.csv_url,
                headers=self.headers,
                stream=True,
                timeout=(10, 60),
                max_bytes=120 * 1024 * 1024,
            )
            if response.status_code != 200:
                logger.error(f"下載失敗，HTTP 狀態碼: {response.status_code}")
                return False
                
            # 串流寫入本地檔案
            with open(self.temp_csv_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            logger.info(f"下載成功，暫存於: {self.temp_csv_path}")
            return True
        except Exception as e:
            logger.error(f"下載 CSV 發生錯誤: {e}")
            return False

    def parse_and_save(self) -> bool:
        """解析下載的 CSV，計算千張大股東與散戶比例並存入 MySQL"""
        if not os.path.exists(self.temp_csv_path):
            logger.error("找不到暫存 CSV 檔案，無法解析")
            return False

        logger.info("開始解析股權分散表...")
        
        # 股權分散表資料暫存結構：{ number: { date: str, class_1_5_sum: float, class_15: float, total_shareholders: int } }
        stock_data = {}
        
        try:
            # 串流讀取，完全避免因檔案過大導致的 OOM (Out Of Memory) 記憶體崩潰
            # 集保所資料編碼通常為 UTF-8，部分歷史可能為 Big5，預設先以 UTF-8 讀取，不符合則回退
            try:
                f = open(self.temp_csv_path, 'r', encoding='utf-8')
                # 測試讀取一行
                f.readline()
                f.seek(0)
            except UnicodeDecodeError:
                f = open(self.temp_csv_path, 'r', encoding='big5')

            reader = csv.reader(f)
            header = next(reader)  # 跳過標題列
            
            row_count = 0
            for row in reader:
                if not row or len(row) < 6:
                    continue
                
                # 欄位索引對齊：
                # 0: 資料日期 (YYYYMMDD)
                # 1: 證券代號
                # 2: 持股分級
                # 3: 人數
                # 4: 股數
                # 5: 占總股數比例%
                
                raw_date = row[0].strip()
                number = row[1].strip()
                
                try:
                    level = int(row[2].strip())
                    people = int(row[3].strip())
                    ratio = float(row[5].strip())
                except ValueError:
                    continue  # 格式錯誤跳過
                
                # 日期轉換 (YYYYMMDD -> YYYY-MM-DD)
                try:
                    formatted_date = f"{raw_date[0:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
                except:
                    continue

                if number not in stock_data:
                    stock_data[number] = {
                        'date': formatted_date,
                        'small_10_ratio': 0.0,
                        'class_1_5_ratio': 0.0,
                        'large_400_ratio': 0.0,
                        'class_15_ratio': 0.0,
                        'total_shareholders': 0,
                        'sum_people_1_15': 0,
                    }

                # 10張以下散戶比例：持股分級 1-3 級 (1~999, 1000~5000, 5001~10000股)
                if 1 <= level <= 3:
                    stock_data[number]['small_10_ratio'] += ratio

                # 20張以下散戶比例：持股分級 1-5 級
                if 1 <= level <= 5:
                    stock_data[number]['class_1_5_ratio'] += ratio

                # 400張以上大戶比例：持股分級 12-15 級 (400~600, 600~800, 800~1000, 1000張以上)
                if 12 <= level <= 15:
                    stock_data[number]['large_400_ratio'] += ratio

                # 千張大股東比例：持股分級 15 級 (1000張以上)
                if level == 15:
                    stock_data[number]['class_15_ratio'] = ratio

                # 合計級距：集保所通常以 17 代表合計
                if level == 17:
                    stock_data[number]['total_shareholders'] = people
                elif 1 <= level <= 15:
                    stock_data[number]['sum_people_1_15'] += people

                row_count += 1
                if row_count % 100000 == 0:
                    logger.info(f"已讀取 {row_count} 行數據...")

            f.close()

            # 準備寫入資料庫的資料
            db_rows = []
            summary_rows = []
            for num, item in stock_data.items():
                tot_ppl = item['total_shareholders'] or item['sum_people_1_15']
                db_rows.append({
                    'date': item['date'],
                    'number': num,
                    'class_1_to_5_ratio': round(item['class_1_5_ratio'], 4),
                    'class_15_ratio': round(item['class_15_ratio'], 4),
                    'total_shareholders': tot_ppl,
                })
                summary_rows.append({
                    'date': item['date'],
                    'number': num,
                    'large_400_pct': round(item['large_400_ratio'], 4),
                    'large_1000_pct': round(item['class_15_ratio'], 4),
                    'small_10_pct': round(item['small_10_ratio'], 4),
                    'small_20_pct': round(item['class_1_5_ratio'], 4),
                    'total_shareholders': tot_ppl,
                    'source': 'tdcc_opendata',
                })

            logger.info(f"解析完成，共有 {len(db_rows)} 檔股票股權分散數據。開始寫入資料庫...")

            # 批次寫入資料庫 (ON DUPLICATE KEY UPDATE)
            if db_rows:
                with self.sql.engine.begin() as conn:
                    sql = """
                        INSERT INTO `stock_shareholder_distribution` (
                            date, number, class_1_to_5_ratio, class_15_ratio, total_shareholders
                        ) VALUES (:date, :number, :class_1_to_5_ratio, :class_15_ratio, :total_shareholders)
                        ON DUPLICATE KEY UPDATE
                            class_1_to_5_ratio=VALUES(class_1_to_5_ratio),
                            class_15_ratio=VALUES(class_15_ratio),
                            total_shareholders=VALUES(total_shareholders)
                    """
                    sql_sum = """
                        INSERT INTO `stock_tdcc_weekly_summary` (
                            date, number, large_400_pct, large_1000_pct, small_10_pct, small_20_pct, total_shareholders, source
                        ) VALUES (
                            :date, :number, :large_400_pct, :large_1000_pct, :small_10_pct, :small_20_pct, :total_shareholders, :source
                        )
                        ON DUPLICATE KEY UPDATE
                            large_400_pct=VALUES(large_400_pct),
                            large_1000_pct=VALUES(large_1000_pct),
                            small_10_pct=VALUES(small_10_pct),
                            small_20_pct=VALUES(small_20_pct),
                            total_shareholders=VALUES(total_shareholders),
                            source=VALUES(source)
                    """
                    batch_size = 2000
                    for i in range(0, len(db_rows), batch_size):
                        conn.execute(text(sql), db_rows[i:i + batch_size])
                        conn.execute(text(sql_sum), summary_rows[i:i + batch_size])

            logger.info("集保股權分散表成功寫入 MySQL (stock_shareholder_distribution + stock_tdcc_weekly_summary)。")
            return True
            
        except Exception as e:
            logger.error(f"❌ 解析/寫入 CSV 發生錯誤: {e}")
            return False
        finally:
            # 清理本地暫存檔案以維持環境整潔
            if os.path.exists(self.temp_csv_path):
                try:
                    os.remove(self.temp_csv_path)
                    logger.info("已清理暫存檔案。")
                except Exception as e_clean:
                    logger.warning(f"清理暫存檔案失敗: {e_clean}")

    def backfill_ticker_history_from_web(self, ticker: str, weeks: int = 12) -> int:
        """
        當指定個股於資料庫內集保週數不足時，自公開集保週表頁面補齊近 weeks 週歷史籌碼集中度並寫回資料庫快取。
        僅寫入資料庫尚未存在之週期（不覆蓋官方 TDCC Open Data 精確級距值）。
        """
        clean = str(ticker or "").strip().upper().replace(".TWO", "").replace(".TW", "").strip()
        if not clean:
            return 0

        url = f"https://histock.tw/stock/large.aspx?no={clean}"
        try:
            time.sleep(random.uniform(1.5, 3.0))
            resp = requests.get(url, headers=self.headers, timeout=12)
            if resp.status_code != 200:
                return 0
            html_text = resp.content.decode("utf-8", errors="replace")
            soup = BeautifulSoup(html_text, "lxml")
            tables = soup.find_all("table")
            if not tables:
                return 0

            parsed_rows: List[Dict[str, Any]] = []
            for tb in tables:
                trs = tb.find_all("tr")
                if len(trs) < 2:
                    continue
                hdr = [c.get_text(strip=True) for c in trs[0].find_all(["th", "td"])]
                if "日期" not in "".join(hdr) or ("籌碼集中度" not in "".join(hdr) and "大戶" not in "".join(hdr)):
                    continue
                for tr in trs[1:weeks + 2]:
                    tds = [c.get_text(strip=True).replace("%", "").replace(",", "") for c in tr.find_all("td")]
                    if len(tds) < 4:
                        continue
                    raw_dt = tds[0].replace("/", "-")
                    if not re.match(r"^\d{4}-\d{2}-\d{2}$", raw_dt):
                        continue
                    try:
                        conc_pct = float(tds[1])  # 400張以上籌碼集中度 (外資+大戶)
                        small_est = max(0.0, round(100.0 - conc_pct, 4))
                    except ValueError:
                        continue
                    parsed_rows.append({
                        "date": raw_dt,
                        "number": clean,
                        "large_400_pct": round(conc_pct, 4),
                        "large_1000_pct": round(conc_pct, 4),
                        "small_10_pct": small_est,
                        "small_20_pct": small_est,
                        "total_shareholders": 0,
                        "source": "histock_weekly",
                    })
                if parsed_rows:
                    break

            if not parsed_rows:
                return 0

            # INSERT IGNORE 確保官方 tdcc_opendata 既有紀錄不被覆寫
            sql_ignore = text("""
                INSERT IGNORE INTO `stock_tdcc_weekly_summary` (
                    date, number, large_400_pct, large_1000_pct, small_10_pct, small_20_pct, total_shareholders, source
                ) VALUES (
                    :date, :number, :large_400_pct, :large_1000_pct, :small_10_pct, :small_20_pct, :total_shareholders, :source
                )
            """)
            with self.sql.engine.begin() as conn:
                conn.execute(sql_ignore, parsed_rows)
            return len(parsed_rows)
        except Exception as e:
            logger.warning(f"補齊 {clean} 集保歷史週表失敗: {e}")
            return 0

    def get_or_fetch_history(self, ticker: str, weeks: int = 12) -> List[Dict[str, Any]]:
        """
        讀取指定個股近 weeks 週之真實集保大戶與散戶持股比例序列（優先 stock_tdcc_weekly_summary，備援合併 stock_shareholder_distribution）。
        """
        clean = str(ticker or "").strip().upper().replace(".TWO", "").replace(".TW", "").strip()
        if not clean:
            return []

        def _load_from_db() -> List[Dict[str, Any]]:
            by_date: Dict[str, Dict[str, Any]] = {}
            with self.sql.engine.connect() as conn:
                rows_old = conn.execute(
                    text("""
                        SELECT date, class_15_ratio, class_1_to_5_ratio, total_shareholders
                        FROM stock_shareholder_distribution
                        WHERE number = :num
                        ORDER BY date DESC
                        LIMIT :lim
                    """),
                    {"num": clean, "lim": weeks},
                ).fetchall()
                for r in rows_old:
                    d_str = r[0].strftime("%Y-%m-%d") if hasattr(r[0], "strftime") else str(r[0])
                    by_date[d_str] = {
                        "date": d_str,
                        "large_pct": round(float(r[1] or 0.0), 2),
                        "small_pct": round(float(r[2] or 0.0), 2),
                        "total_shareholders": int(r[3] or 0),
                    }

                rows_sum = conn.execute(
                    text("""
                        SELECT date, large_400_pct, large_1000_pct, small_10_pct, small_20_pct, total_shareholders, source
                        FROM stock_tdcc_weekly_summary
                        WHERE number = :num
                        ORDER BY date DESC
                        LIMIT :lim
                    """),
                    {"num": clean, "lim": weeks},
                ).fetchall()
                for r in rows_sum:
                    d_str = r[0].strftime("%Y-%m-%d") if hasattr(r[0], "strftime") else str(r[0])
                    l400 = float(r[1] or 0.0)
                    l1000 = float(r[2] or 0.0)
                    s10 = float(r[3] or 0.0)
                    s20 = float(r[4] or 0.0)
                    by_date[d_str] = {
                        "date": d_str,
                        "large_pct": round(l400 if l400 > 0 else l1000, 2),
                        "small_pct": round(s10 if s10 > 0 else s20, 2),
                        "total_shareholders": int(r[5] or 0),
                    }
            return [by_date[k] for k in sorted(by_date.keys())[-weeks:]]

        records = _load_from_db()
        if len(records) < 4:
            added = self.backfill_ticker_history_from_web(clean, weeks=weeks)
            if added > 0:
                records = _load_from_db()
        return records

    def run(self) -> bool:
        """下載並解析更新全市場最新集保股權分散表"""
        if self.download_csv():
            return self.parse_and_save()
        return False

if __name__ == "__main__":
    manager = TDCCDistributionManager()
    manager.run()
