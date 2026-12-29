import mysql.connector
import pymysql
from datetime import date, datetime
from decimal import Decimal
import math
from sqlalchemy import bindparam, create_engine, text, types
import pandas as pd
import logging

logger = logging.getLogger(__name__)

import os
import random
import time
from dotenv import load_dotenv
from typing import Dict, Any, Optional, List, Callable, TypeVar

T = TypeVar("T")


def clean_finite_float(val: Any, round_digits: Optional[int] = None) -> Optional[float]:
    """將輸入安全轉換為有限浮點數，過濾 None、NaN、Inf 與非數值字串以確保 MySQL 與 JSON 安全。"""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        stripped = val.strip().replace(",", "")
        if stripped in ("", "-", "N/A", "nan", "NaN", "inf", "-inf", "Infinity", "-Infinity"):
            return None
        val = stripped
    try:
        num = float(val)
        if math.isnan(num) or math.isinf(num):
            return None
        return round(num, round_digits) if round_digits is not None else num
    except (ValueError, TypeError):
        return None


def is_mysql_deadlock_error(exc: Exception) -> bool:
    """判定例外是否為 MySQL Deadlock (1213) 或鎖定逾時 (1205)。"""
    orig = getattr(exc, "orig", exc)
    code = None
    if getattr(orig, "args", None):
        try:
            code = int(orig.args[0])
        except (ValueError, TypeError):
            code = None
    if code in (1213, 1205):
        return True
    msg = str(exc).lower()
    return "deadlock found" in msg or "1213" in msg or "lock wait timeout" in msg


def retry_on_deadlock(
    fn: Callable[[], T],
    max_retries: int = 3,
    base_delay: float = 0.25,
    op_name: str = "MySQL 寫入",
) -> T:
    """當發生 MySQL Deadlock (1213) 時以指數退避與隨機抖動重新執行交易。"""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not is_mysql_deadlock_error(exc):
                raise
            delay = (base_delay * (2 ** attempt)) + random.uniform(0.05, 0.25)
            logger.warning(
                f"[Deadlock Retry] {op_name} 遭遇資料庫鎖衝突，第 {attempt + 1}/{max_retries} 次將於 {delay:.2f}s 後重試: {exc}"
            )
            time.sleep(delay)
    raise RuntimeError(f"{op_name} 重試次數耗盡")

# Use consistent .env loading relative to this file
env_path = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(env_path):
    load_dotenv(env_path)
else:
    # Try parent directory as fallback
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))

class OP_Fun:
    # Use class-level variables to ensure singleton engine/pool
    _engine = None
    _db_config = {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': os.getenv('DB_PORT', '3306'),
        'user': os.getenv('DB_USER', 'root'),
        'password': os.getenv('DB_PASSWORD', ''),
        'database': os.getenv('DB_NAME', 'stock_tw_analyse')
    }

    def __init__(self) -> None:
        if OP_Fun._engine is None:
            OP_Fun._engine = create_engine(
                f"mysql+pymysql://{self._db_config['user']}:{self._db_config['password']}@"
                f"{self._db_config['host']}:{self._db_config['port']}/{self._db_config['database']}?charset=utf8mb4",
                pool_size=10,
                max_overflow=20,
                pool_recycle=3600,
                pool_pre_ping=True
            )
        self.engine = OP_Fun._engine
        self.db_config = OP_Fun._db_config

    def upload_all(self, data: pd.DataFrame, table_name: str) -> None:
        """原本的通用上傳函式，供 stock_cost 使用"""
        if data.empty:
            return

        dtype_dict = {}
        if 'number' in data.columns:
            dtype_dict['number'] = types.VARCHAR(20)

        date_col = 'Date' if 'Date' in data.columns else ('日期' if '日期' in data.columns else None)
        if date_col:
            dtype_dict[date_col] = types.DateTime() if 'Date' in data.columns else types.VARCHAR(20)

        import threading
        temp_table = f"{table_name}_temp_{threading.get_ident()}"
        try:
            data.to_sql(name=temp_table, con=self.engine, if_exists='replace', index=False, dtype=dtype_dict, method='multi')
            with self.engine.begin() as conn:
                check_table = conn.execute(text(f"SHOW TABLES LIKE '{table_name}'")).fetchone()
                if not check_table:
                    conn.execute(text(f"CREATE TABLE `{table_name}` LIKE `{temp_table}`"))
                    if date_col and 'number' in data.columns:
                        index_name = f"idx_{table_name}_unique"
                        conn.execute(text(f"ALTER TABLE `{table_name}` ADD UNIQUE INDEX `{index_name}` (`{date_col}`, `number`)"))

                # 採用 ON DUPLICATE KEY UPDATE 以符合標準並確保數據一致性
                cols_list = [f"`{c}`" for c in data.columns]
                # 排除唯一索引鍵 (Date, number)
                update_list = [f"{c}=VALUES({c})" for c in cols_list if c.replace("`", "") not in [date_col, 'number', '日期']]

                if update_list:
                    insert_sql = f"INSERT INTO `{table_name}` ({', '.join(cols_list)}) SELECT {', '.join(cols_list)} FROM `{temp_table}` ON DUPLICATE KEY UPDATE {', '.join(update_list)}"
                else:
                    insert_sql = f"INSERT IGNORE INTO `{table_name}` SELECT * FROM `{temp_table}`"

                conn.execute(text(insert_sql))
            logger.info(f"成功更新 {table_name}")
        except Exception as e:
            logger.error(f"上傳至 {table_name} 失敗: {e}")
            raise
        finally:
            try:
                with self.engine.begin() as cleanup_conn:
                    cleanup_conn.execute(text(f"DROP TABLE IF EXISTS `{temp_table}`"))
            except Exception as cleanup_err:
                logger.warning(f"清理暫存表 {temp_table} 失敗: {cleanup_err}")

    def get_cost_data(self, table_name, columns_name='*', stock_number=None):
        """讀取資料函式"""
        try:
            if stock_number:
                query = f"SELECT {columns_name} FROM {table_name} WHERE number = :num"
                df = pd.read_sql(text(query), con=self.engine, params={'num': stock_number})
            else:
                query = f"SELECT {columns_name} FROM {table_name}"
                df = pd.read_sql(text(query), con=self.engine)
            return df
        except Exception as e:
            logger.error(f"讀取 {table_name} 失敗: {e}")
            return pd.DataFrame()

    def _fix_investor_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix garbled column names (Big5/UTF-8 mismatch) for stock_investor table."""
        if df.empty:
            return df

        # Mapping based on standard TWSE major institutional traders table format
        # Expanded to cover more variations and shifts
        mapping = {
            0: '日期',
            1: 'number',
            2: '證券名稱',
            3: '外陸資買進股數',
            4: '外陸資賣出股數',
            5: '外陸資買賣超股數(不含外資自營商)',
            6: '外資自營商買進股數',
            7: '外資自營商賣出股數',
            8: '外資自營商買賣超股數',
            9: '投信買進股數',
            10: '投信賣出股數',
            11: '投信買賣超股數',
            12: '自營商買賣超股數(合計)',
            13: '自營商買進股數(自行買賣)',
            14: '自營商賣出股數(自行買賣)',
            15: '自營商買賣超股數(自行買賣)',
            16: '自營商買進股數(避險)',
            17: '自營商賣出股數(避險)',
            18: '自營商買賣超股數(避險)',
            19: '三大法人買賣超股數'
        }

        # Apply mapping to existing columns safely
        new_cols = list(df.columns)
        for idx, name in mapping.items():
            if idx < len(new_cols):
                new_cols[idx] = name

        df.columns = new_cols
        return df

    @staticmethod
    def _df_to_cache_payload(df: pd.DataFrame) -> Dict[str, Any]:
        """將 DataFrame 轉為嚴格符合 JSON 規範（無 NaN/Inf/Decimal/Timestamp）之純 Python 字典，供 Redis 安全快取。"""
        def _clean_cell(val: Any) -> Any:
            if val is None:
                return None
            if isinstance(val, Decimal):
                f_val = float(val)
                return None if (math.isnan(f_val) or math.isinf(f_val)) else f_val
            if isinstance(val, (datetime, date, pd.Timestamp)):
                return val.strftime("%Y-%m-%d")
            if hasattr(val, "item") and callable(getattr(val, "item")):
                val = val.item()
            if isinstance(val, float):
                return None if (math.isnan(val) or math.isinf(val)) else val
            try:
                if pd.isna(val):
                    return None
            except Exception:
                pass
            return val

        cols = [str(c) for c in df.columns]
        rows = [[_clean_cell(v) for v in rec] for rec in df.itertuples(index=False, name=None)]
        return {"columns": cols, "rows": rows}

    @staticmethod
    def _cache_payload_to_df(payload: Any) -> Optional[pd.DataFrame]:
        """自 Redis 快取字典還原 DataFrame。"""
        if not isinstance(payload, dict) or "columns" not in payload or "rows" not in payload:
            return None
        return pd.DataFrame(payload["rows"], columns=payload["columns"])

    def _query_table_by_date_chunks(
        self,
        table_name: str,
        target_dates: list,
        chunk_size: int = 50,
        ticker: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        以分批參數化 WHERE date IN :dates 查詢指定資料表，並支援選填單股 ticker 精準索引過濾。

        Args:
            table_name: 資料表白名單名稱 ('stock_investor_tw', 'stock_investor', 'stock_margin_balance')。
            target_dates: 目標日期字串陣列 (YYYY-MM-DD)。
            chunk_size: 單次 IN 子句最大日期數量，預設 50。
            ticker: 選填單股代號（如 '2330'），提供時以複合主鍵 (date, number) 秒級點查詢。

        Returns:
            pd.DataFrame: 合併後之查詢結果。
        """
        allowed_tables = {"stock_investor_tw", "stock_investor", "stock_margin_balance"}
        if table_name not in allowed_tables or not target_dates:
            return pd.DataFrame()

        clean_dates = [str(d).strip().replace("/", "-") for d in target_dates if d]
        if not clean_dates:
            return pd.DataFrame()

        clean_ticker = (
            str(ticker).strip().upper().replace(".TWO", "").replace(".TW", "").strip()
            if ticker
            else ""
        )

        chunk_size = max(1, int(chunk_size))
        chunks = []
        t0 = time.time()
        for i in range(0, len(clean_dates), chunk_size):
            batch_dates = list(clean_dates[i:i + chunk_size])
            if clean_ticker:
                stmt = text(
                    f"SELECT * FROM `{table_name}` WHERE date IN :dates AND number = :num"
                ).bindparams(bindparam("dates", expanding=True))
                query_params: Dict[str, Any] = {"dates": batch_dates, "num": clean_ticker}
            else:
                stmt = text(
                    f"SELECT * FROM `{table_name}` WHERE date IN :dates"
                ).bindparams(bindparam("dates", expanding=True))
                query_params = {"dates": batch_dates}

            df_part = pd.read_sql(stmt, con=self.engine, params=query_params)
            if not df_part.empty:
                chunks.append(df_part)
        elapsed = time.time() - t0
        if elapsed > 0.5:
            logger.info(
                f"[SQL耗時] {table_name} 分批查詢 ({len(clean_dates)} 日, batch={chunk_size}, ticker={clean_ticker or 'ALL'}) 耗時 {elapsed:.2f} s"
            )
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()

    def get_latest_investor_data(
        self,
        days: int = 30,
        target_dates: Optional[list] = None,
        chunk_size: int = 50,
        ticker: Optional[str] = None,
        min_daily_coverage: int = 1200,
    ) -> pd.DataFrame:
        """
        合併 stock_investor_tw (上市+上櫃標準新表) 與 stock_investor (歷史備援舊表) 近 days 個交易日資料。

        SQL 查詢邏輯：
        1. 若傳入單股 ticker，先清洗 .TW / .TWO 後綴並以複合索引 (date, number) 精準查詢該股歷史，避免全市場掃描。
        2. 若為全市場查詢且 days <= 30、未指定 target_dates，優先讀取 300 秒 JSON 安全 Redis 快取。
        3. 按日檢查 stock_investor_tw 涵蓋筆數：全市場查詢當日筆數 >= min_daily_coverage (預設 1200) 時，
           代表該日已完整涵蓋上市與上櫃資料，自動略過舊表 stock_investor 該日之重複掃描；未達標之歷史日期仍自動補查舊表。

        Returns:
            pd.DataFrame: 正規化後之三大法人籌碼 DataFrame。
        """
        days = max(1, int(days))
        clean_ticker = (
            str(ticker).strip().upper().replace(".TWO", "").replace(".TW", "").strip()
            if ticker
            else ""
        )
        use_market_cache = (not clean_ticker) and (target_dates is None) and (days <= 30)
        cache_key = f"investor_latest_df_v2_{days}"

        if use_market_cache:
            try:
                from django.core.cache import cache
                cached_payload = cache.get(cache_key)
                cached_df = self._cache_payload_to_df(cached_payload)
                if cached_df is not None and not cached_df.empty:
                    return cached_df.copy()
            except Exception:
                pass

        frames = []

        if target_dates is not None:
            resolved_dates = sorted(
                {str(d).strip().replace("/", "-") for d in target_dates if d},
                reverse=True,
            )
        else:
            date_set = set()
            if clean_ticker:
                for tbl in ("stock_investor_tw", "stock_investor"):
                    try:
                        df_d = pd.read_sql(
                            text(
                                f"SELECT DISTINCT date FROM `{tbl}` "
                                "WHERE number = :num AND date >= '1990-01-01' "
                                "ORDER BY date DESC LIMIT :lim"
                            ),
                            con=self.engine,
                            params={"num": clean_ticker, "lim": days},
                        )
                        for d_val in df_d["date"].tolist():
                            if d_val is not None:
                                d_str = d_val.strftime("%Y-%m-%d") if hasattr(d_val, "strftime") else str(d_val).replace("/", "-")
                                date_set.add(d_str)
                    except Exception as e_d:
                        logger.warning(f"查詢 {tbl} ({clean_ticker}) 最新交易日清單失敗: {e_d}")
            else:
                try:
                    df_bench = pd.read_sql(
                        text(
                            "SELECT DISTINCT date FROM `stock_investor_tw` "
                            "WHERE number IN ('2330', '6488') AND date >= '1990-01-01' "
                            "ORDER BY date DESC LIMIT :lim"
                        ),
                        con=self.engine,
                        params={"lim": days * 2},
                    )
                    for d_val in df_bench["date"].tolist():
                        if d_val is not None:
                            d_str = d_val.strftime("%Y-%m-%d") if hasattr(d_val, "strftime") else str(d_val).replace("/", "-")
                            date_set.add(d_str)
                except Exception:
                    pass

                if len(date_set) < days:
                    for tbl in ("stock_investor_tw", "stock_investor"):
                        try:
                            df_d = pd.read_sql(
                                text(f"SELECT DISTINCT date FROM `{tbl}` WHERE date >= '1990-01-01' ORDER BY date DESC LIMIT :lim"),
                                con=self.engine,
                                params={"lim": days},
                            )
                            for d_val in df_d["date"].tolist():
                                if d_val is not None:
                                    d_str = d_val.strftime("%Y-%m-%d") if hasattr(d_val, "strftime") else str(d_val).replace("/", "-")
                                    date_set.add(d_str)
                        except Exception as e_d:
                            logger.warning(f"查詢 {tbl} 最新交易日清單失敗: {e_d}")
            resolved_dates = sorted(date_set, reverse=True)[:days]

        if not resolved_dates:
            return pd.DataFrame()

        covered_dates: set = set()

        # 1. 分批讀取新表 stock_investor_tw
        try:
            df_tw = self._query_table_by_date_chunks(
                "stock_investor_tw",
                resolved_dates,
                chunk_size=chunk_size,
                ticker=clean_ticker or None,
            )
            if not df_tw.empty:
                df_tw = df_tw.copy()
                df_tw.rename(columns={
                    'date': '日期',
                    'name': '證券名稱',
                    'foreign_net': '外陸資買賣超股數(不含外資自營商)',
                    'trust_net': '投信買賣超股數',
                    'dealer_net': '自營商買賣超股數(自行買賣)',
                    'total_net': '三大法人買賣超股數'
                }, inplace=True)

                if '自營商買賣超股數(避險)' not in df_tw.columns:
                    df_tw['自營商買賣超股數(避險)'] = 0.0
                if '自營商買賣超股數' not in df_tw.columns:
                    df_tw['自營商買賣超股數'] = df_tw.get('自營商買賣超股數(自行買賣)', 0.0)

                norm_tw_dates = df_tw['日期'].astype(str).str.replace('/', '-', regex=False)
                if clean_ticker:
                    covered_dates = set(norm_tw_dates.unique().tolist())
                else:
                    counts_by_day = norm_tw_dates.value_counts()
                    covered_dates = {
                        str(dt_key)
                        for dt_key, row_cnt in counts_by_day.items()
                        if int(row_cnt) >= int(min_daily_coverage)
                    }

                frames.append(df_tw)
        except Exception as e_new:
            logger.warning(f"Query stock_investor_tw in get_latest_investor_data failed: {e_new}")

        # 2. 僅針對新表未達涵蓋門檻之缺失日期，分批補查舊表 stock_investor
        fallback_dates = [d for d in resolved_dates if d not in covered_dates]
        if fallback_dates:
            try:
                df_old = self._query_table_by_date_chunks(
                    "stock_investor",
                    fallback_dates,
                    chunk_size=chunk_size,
                    ticker=clean_ticker or None,
                )
                df_old = self._fix_investor_columns(df_old)
                if not df_old.empty:
                    frames.append(df_old)
            except Exception as e:
                logger.error(f"Failed to fetch latest investor data from fallback table: {e}")

        # 3. 合併並去重 (同一 number+日期 優先保留新表資料)
        if not frames:
            return pd.DataFrame()

        merged = pd.concat(frames, ignore_index=True)
        date_col = '日期' if '日期' in merged.columns else 'date'
        merged[date_col] = merged[date_col].astype(str).str.replace('/', '-', regex=False)
        merged['number'] = merged['number'].astype(str).str.strip()
        merged.drop_duplicates(subset=['number', date_col], keep='first', inplace=True)

        if use_market_cache and not merged.empty:
            try:
                from django.core.cache import cache
                cache.set(cache_key, self._df_to_cache_payload(merged), 300)
            except Exception:
                pass

        return merged

    def get_dynamic_batch_size(self) -> int:
        """
        依據環境變數或本機實體記憶體限制，動態計算分塊寫入批次大小。
        """
        # 優先讀取環境變數
        env_batch = os.getenv('MYSQL_BATCH_SIZE')
        if env_batch:
            try:
                return int(env_batch)
            except ValueError:
                pass

        try:
            import psutil
            virtual_mem = psutil.virtual_memory()
            available_gb = virtual_mem.available / (1024.0 ** 3)
            # 可用實體記憶體小於 4.0 GB 則限流為 100 筆，否則為 200 筆
            if available_gb < 4.0:
                return 100
            else:
                return 200
        except ImportError:
            # Fallback 預設安全批次大小
            return 200

    def upload_bulk_dynamic(self, df: pd.DataFrame, table_name: str) -> None:
        """
        自適應記憶體限制的動態分塊批次寫入。
        使用 ON DUPLICATE KEY UPDATE 處理重複資料。
        """
        if df.empty:
            return

        import math
        batch_size = self.get_dynamic_batch_size()
        logger.info(f"開始執行自適應批次寫入，目標表：{table_name}，動態批次大小：{batch_size}")

        date_col = 'Date' if 'Date' in df.columns else ('日期' if '日期' in df.columns else None)

        # 先確認/初始化表結構 (獨立交易，避免長時間佔鎖)
        def _ensure_table() -> None:
            with self.engine.begin() as conn:
                check_table = conn.execute(text(f"SHOW TABLES LIKE '{table_name}'")).fetchone()
                if not check_table:
                    logger.info(f"偵測到資料表 {table_name} 不存在，正在執行初始化...")
                    from sqlalchemy import types
                    dtype_dict = {}
                    if 'number' in df.columns:
                        dtype_dict['number'] = types.VARCHAR(20)
                    if date_col:
                        dtype_dict[date_col] = types.VARCHAR(20)
                    df.head(0).to_sql(name=table_name, con=conn, if_exists='replace', index=False, dtype=dtype_dict)

                    if date_col and 'number' in df.columns:
                        index_name = f"idx_{table_name}_unique"
                        conn.execute(text(f"ALTER TABLE `{table_name}` ADD UNIQUE INDEX `{index_name}` (`{date_col}`, `number`)"))
                    logger.info(f"已成功建立資料表 {table_name} 與唯一索引。")

        _ensure_table()

        cols = ", ".join([f"`{c}`" for c in df.columns])
        placeholders = ", ".join(["%s"] * len(df.columns))
        update_cols = ", ".join([f"`{c}`=VALUES(`{c}`)" for c in df.columns if c not in [date_col, 'number', '日期']])

        if update_cols:
            sql = f"INSERT INTO `{table_name}` ({cols}) VALUES ({placeholders}) ON DUPLICATE KEY UPDATE {update_cols}"
        else:
            sql = f"INSERT IGNORE INTO `{table_name}` ({cols}) VALUES ({placeholders})"

        # 清洗 NaN/Inf 轉為 None，確保資料庫與後續 JSON 序列化安全性
        df_clean = df.where(pd.notna(df), None)
        data_list = [
            tuple(None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v for v in row)
            for row in df_clean.values
        ]

        # 逐分塊獨立交易 + Deadlock (1213) 指數退避重試
        total_rows = len(data_list)
        for i in range(0, total_rows, batch_size):
            chunk = data_list[i:i + batch_size]

            def _write_chunk() -> None:
                with self.engine.begin() as conn:
                    conn.exec_driver_sql(sql, chunk)

            try:
                retry_on_deadlock(_write_chunk, max_retries=3, op_name=f"{table_name}[{i}:{i + len(chunk)}]")
            except Exception as e:
                logger.error(f"批次寫入失敗於區間 {i} 至 {i + len(chunk)}: {e}")
                raise e

        logger.info(f"自適應批次寫入完成：{table_name} (共 {total_rows} 筆，分為 {math.ceil(total_rows / batch_size)} 個批次)")

    def upload_investor_bulk(self, df, table_name='stock_investor'):
        """三大法人批量寫入，已重構為呼叫自適應批次寫入"""
        self.upload_bulk_dynamic(df, table_name)


    def init_financial_tables(self):
        """初始化財報相關資料表"""
        queries = [
            # 股票基本資訊表 (TW)
            """
            CREATE TABLE IF NOT EXISTS stocks_tw (
                symbol VARCHAR(20) PRIMARY KEY,
                name VARCHAR(100),
                market VARCHAR(20),
                status VARCHAR(20) NOT NULL DEFAULT 'active',
                asset_type VARCHAR(30) NOT NULL DEFAULT 'stock',
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_tw_status_type (status, asset_type)
            )
            """,
            # 股票基本資訊表 (US)
            """
            CREATE TABLE IF NOT EXISTS stocks_us (
                symbol VARCHAR(20) PRIMARY KEY,
                name VARCHAR(100),
                market VARCHAR(20),
                cik VARCHAR(20),
                status VARCHAR(20) NOT NULL DEFAULT 'active',
                asset_type VARCHAR(30) NOT NULL DEFAULT 'stock',
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_us_status_type (status, asset_type)
            )
            """,
            # 股價表 (TW) - 確保 Date + number 唯一索引防重寫
            """
            CREATE TABLE IF NOT EXISTS stock_cost (
                number VARCHAR(20) NOT NULL,
                Date DATETIME NOT NULL,
                Open DOUBLE DEFAULT NULL,
                High DOUBLE DEFAULT NULL,
                Low DOUBLE DEFAULT NULL,
                Close DOUBLE DEFAULT NULL,
                Volume BIGINT DEFAULT NULL,
                UNIQUE KEY idx_stock_cost_unique (Date, number),
                KEY idx_stock_cost_number (number)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            # 財報原始數據表 (TW) - 窄表格式
            """
            CREATE TABLE IF NOT EXISTS financial_raw_tw (
                id INT AUTO_INCREMENT PRIMARY KEY,
                symbol VARCHAR(20),
                year INT,
                quarter INT,
                statement_type ENUM('IS', 'BS', 'CF'),
                item_name VARCHAR(255),
                amount DECIMAL(32, 4),
                UNIQUE KEY idx_unique_item (symbol, year, quarter, statement_type, item_name)
            )
            """,
            # 財報原始數據表 (US) - 窄表格式
            """
            CREATE TABLE IF NOT EXISTS financial_raw_us (
                id INT AUTO_INCREMENT PRIMARY KEY,
                symbol VARCHAR(20),
                year INT,
                quarter INT,
                statement_type ENUM('IS', 'BS', 'CF'),
                item_name VARCHAR(255),
                amount DECIMAL(32, 4),
                UNIQUE KEY idx_unique_item (symbol, year, quarter, statement_type, item_name)
            )
            """,
            # 股價表 (US) - 歷史收盤
            """
            CREATE TABLE IF NOT EXISTS stock_cost_us (
                number VARCHAR(20),
                Date DATETIME,
                Open FLOAT,
                High FLOAT,
                Low FLOAT,
                Close FLOAT,
                Volume BIGINT,
                UNIQUE KEY idx_unique_date (Date, number)
            )
            """,
            # 新增：三大法人買賣表 (TW) - 標準英文欄位
            """
            CREATE TABLE IF NOT EXISTS stock_investor_tw (
                date DATE NOT NULL,
                number VARCHAR(20) NOT NULL,
                name VARCHAR(100) DEFAULT NULL,
                foreign_buy DECIMAL(18, 4) DEFAULT 0.0000,
                foreign_sell DECIMAL(18, 4) DEFAULT 0.0000,
                foreign_net DECIMAL(18, 4) DEFAULT 0.0000,
                trust_buy DECIMAL(18, 4) DEFAULT 0.0000,
                trust_sell DECIMAL(18, 4) DEFAULT 0.0000,
                trust_net DECIMAL(18, 4) DEFAULT 0.0000,
                dealer_buy DECIMAL(18, 4) DEFAULT 0.0000,
                dealer_sell DECIMAL(18, 4) DEFAULT 0.0000,
                dealer_net DECIMAL(18, 4) DEFAULT 0.0000,
                total_net DECIMAL(18, 4) DEFAULT 0.0000,
                PRIMARY KEY (date, number),
                UNIQUE INDEX idx_investor_tw_unique (date, number)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            # 新增：融資融券信用交易餘額表 (TW)
            """
            CREATE TABLE IF NOT EXISTS stock_margin_balance (
                date DATE NOT NULL,
                number VARCHAR(20) NOT NULL,
                margin_purchase DECIMAL(18, 4) DEFAULT 0.0000,
                margin_sales DECIMAL(18, 4) DEFAULT 0.0000,
                margin_balance DECIMAL(18, 4) DEFAULT 0.0000,
                short_sale DECIMAL(18, 4) DEFAULT 0.0000,
                short_covering DECIMAL(18, 4) DEFAULT 0.0000,
                short_balance DECIMAL(18, 4) DEFAULT 0.0000,
                margin_utilization_rate DECIMAL(8, 4) DEFAULT 0.0000,
                short_utilization_rate DECIMAL(8, 4) DEFAULT 0.0000,
                PRIMARY KEY (date, number),
                UNIQUE INDEX idx_margin_unique (date, number)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            # 新增：集保所股權分散與大股東持股表 (TW)
            """
            CREATE TABLE IF NOT EXISTS stock_shareholder_distribution (
                date DATE NOT NULL,
                number VARCHAR(20) NOT NULL,
                class_1_to_5_ratio DECIMAL(8, 4) DEFAULT 0.0000,
                class_15_ratio DECIMAL(8, 4) DEFAULT 0.0000,
                total_shareholders INT DEFAULT 0,
                PRIMARY KEY (date, number),
                UNIQUE INDEX idx_distribution_unique (date, number)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            # 修正欄位長度若已存在則變更
            "ALTER TABLE financial_raw_tw MODIFY COLUMN amount DECIMAL(32, 4)",
            "ALTER TABLE financial_raw_us MODIFY COLUMN amount DECIMAL(32, 4)"
        ]
        with self.engine.begin() as conn:
            for q in queries:
                conn.execute(text(q))
        logger.info("財報資料表初始化完成")

    def init_ai_prediction_tables(self):
        """初始化 AI 預測結果快取與軌跡資料表"""
        queries = [
            """
            CREATE TABLE IF NOT EXISTS stock_ai_predictions (
                id INT AUTO_INCREMENT PRIMARY KEY,
                symbol VARCHAR(20),
                date DATE COMMENT '預測產生的基準日',
                pred_day_1 FLOAT,
                pred_day_2 FLOAT,
                pred_day_3 FLOAT,
                pred_day_4 FLOAT,
                pred_day_5 FLOAT,
                trend_probability FLOAT COMMENT '綜合看漲機率',
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                UNIQUE KEY idx_unique_prediction (symbol, date)
            )
            """
        ]
        try:
            with self.engine.begin() as conn:
                for q in queries:
                    conn.execute(text(q))
            logger.info("AI 預測資料表 stock_ai_predictions 初始化完成")
        except Exception as e:
            logger.error(f"初始化 AI 預測資料表失敗: {e}")

    def bulk_upsert_raw_financials(self, df, market='tw'):
        """
        批量更新財報原始數據
        df 欄位應包含: symbol, year, quarter, statement_type, item_name, amount
        """
        if df.empty:
            return

        table_name = f'financial_raw_{market}'
        cols = ["symbol", "year", "quarter", "statement_type", "item_name", "amount"]

        # 資料清洗：過濾掉非有限數值 (NaN, Inf) 以防 MySQL 報錯
        import numpy as np
        df = df.copy()
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        df = df[np.isfinite(df['amount'])].copy()

        if df.empty:
            return

        sql = f"""
            INSERT INTO {table_name} (symbol, year, quarter, statement_type, item_name, amount)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE amount = VALUES(amount)
        """
        data_list = [tuple(x) for x in df[cols].values]
        chunk_size = 500
        for i in range(0, len(data_list), chunk_size):
            chunk = data_list[i:i + chunk_size]

            def _write_fin_chunk() -> None:
                with self.engine.begin() as conn:
                    conn.exec_driver_sql(sql, chunk)

            try:
                retry_on_deadlock(_write_fin_chunk, max_retries=3, op_name=f"{table_name}[{i}:{i + len(chunk)}]")
            except Exception as e:
                logger.error(f"{market.upper()} 財報數據寫入失敗: {e}")
                raise e

        logger.info(f"{market.upper()} 財報數據批量寫入完成：{len(df)} 筆")

    def upsert_stocks_info(
        self,
        df,
        market: str = 'tw',
        mark_missing_inactive: bool = False,
        min_expected_count: int = 0,
        scoped_market_filter: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        更新台／美股公司基本資訊清單，支援 asset_type 分類與達安全筆數門檻時執行缺席標的軟下市 (status='inactive')。
        """
        if df.empty:
            return {"upserted": 0, "inactivated": 0}

        market_norm = str(market or 'tw').strip().lower()
        table_name = f'stocks_{market_norm}'
        clean_df = df.copy()
        clean_df['symbol'] = clean_df['symbol'].astype(str).str.strip().str.upper()
        clean_df['name'] = clean_df['name'].astype(str).str.strip().str[:100]
        clean_df = clean_df[clean_df['symbol'] != ''].drop_duplicates(subset=['symbol'], keep='first')
        if clean_df.empty:
            return {"upserted": 0, "inactivated": 0}

        if 'asset_type' not in clean_df.columns:
            clean_df['asset_type'] = 'stock'
        clean_df['asset_type'] = clean_df['asset_type'].fillna('stock').astype(str).str.strip().str.lower().str[:30]
        if 'status' not in clean_df.columns:
            clean_df['status'] = 'active'
        clean_df['status'] = clean_df['status'].fillna('active').astype(str).str.strip().str.lower().str[:20]

        if market_norm == 'tw':
            cols = ["symbol", "name", "market", "status", "asset_type"]
            update_clause = (
                "name = VALUES(name), market = VALUES(market), "
                "status = VALUES(status), asset_type = VALUES(asset_type)"
            )
            placeholders = "%s, %s, %s, %s, %s"
        else:
            if 'cik' not in clean_df.columns:
                clean_df['cik'] = None
            cols = ["symbol", "name", "market", "cik", "status", "asset_type"]
            update_clause = (
                "name = VALUES(name), market = VALUES(market), cik = VALUES(cik), "
                "status = VALUES(status), asset_type = VALUES(asset_type)"
            )
            placeholders = "%s, %s, %s, %s, %s, %s"

        sql = f"""
            INSERT INTO {table_name} ({', '.join(cols)})
            VALUES ({placeholders})
            ON DUPLICATE KEY UPDATE {update_clause}
        """
        data_list = [tuple(x) for x in clean_df[cols].values]
        valid_symbols = clean_df['symbol'].tolist()
        inactivated_count = 0

        with self.engine.begin() as conn:
            try:
                batch_size = 500
                for idx in range(0, len(data_list), batch_size):
                    conn.exec_driver_sql(sql, data_list[idx:idx + batch_size])

                if mark_missing_inactive and min_expected_count > 0 and len(valid_symbols) >= int(min_expected_count):
                    # 分批比對缺席標的並標記 status='inactive'，避免一次性長清單 IN 子句逾時或誤殺
                    active_set = set(valid_symbols)
                    if scoped_market_filter:
                        existing_rows = conn.execute(
                            text(f"SELECT symbol FROM {table_name} WHERE market = :mkt AND status = 'active'"),
                            {"mkt": str(scoped_market_filter).strip()},
                        ).fetchall()
                    else:
                        existing_rows = conn.execute(
                            text(f"SELECT symbol FROM {table_name} WHERE status = 'active'")
                        ).fetchall()

                    missing_syms = [r[0] for r in existing_rows if r and r[0] and str(r[0]).strip().upper() not in active_set]
                    if missing_syms:
                        inact_stmt = text(
                            f"UPDATE {table_name} SET status = 'inactive' WHERE symbol IN :syms"
                        ).bindparams(bindparam("syms", expanding=True))
                        for idx in range(0, len(missing_syms), 500):
                            chunk_syms = missing_syms[idx:idx + 500]
                            res = conn.execute(inact_stmt, {"syms": chunk_syms})
                            inactivated_count += int(res.rowcount or 0)

                logger.info(
                    f"{market_norm.upper()} 股票資訊更新完成：寫入 {len(data_list)} 筆，軟下市標記 {inactivated_count} 筆"
                )
                return {"upserted": len(data_list), "inactivated": inactivated_count}
            except Exception as e:
                logger.error(f"{market_norm.upper()} 股票資訊更新失敗: {e}")
                raise e

    def upsert_stock_table_tw(self, df: pd.DataFrame, scoped_markets: Optional[List[str]] = None) -> int:
        """
        同步更新台股詳細產業與 CFI Code 清單至 stock_table_tw（補充 stocks_tw 缺口）。
        """
        if df.empty:
            return 0

        required_cols = [
            "有價證卷代號", "有價證卷名稱", "國際證卷辨識號碼(ISIN Code)",
            "上市日", "市場別", "產業別", "CFI Code", "備註",
        ]
        clean_df = df.copy()
        for col in required_cols:
            if col not in clean_df.columns:
                clean_df[col] = ""
            clean_df[col] = clean_df[col].fillna("").astype(str).str.strip()

        clean_df = clean_df[clean_df["有價證卷代號"] != ""].drop_duplicates(subset=["有價證卷代號"], keep="first")
        if clean_df.empty:
            return 0

        symbols = clean_df["有價證卷代號"].tolist()
        markets_to_clean = scoped_markets or sorted(
            {m for m in clean_df["市場別"].tolist() if m}
        )

        with self.engine.begin() as conn:
            # 移除本次將重寫代號或同市場舊紀錄（避免缺乏主鍵造成重複累加）
            for idx in range(0, len(symbols), 500):
                conn.execute(
                    text("DELETE FROM stock_table_tw WHERE `有價證卷代號` IN :syms").bindparams(
                        bindparam("syms", expanding=True)
                    ),
                    {"syms": symbols[idx:idx + 500]},
                )
            if markets_to_clean:
                # 保留歷史或非目標市場，僅更新本次有完整清單覆蓋之市場別
                pass

            max_idx_row = conn.execute(text("SELECT COALESCE(MAX(`index`), 0) FROM stock_table_tw")).fetchone()
            start_idx = int(max_idx_row[0] or 0) + 1 if max_idx_row else 1

            insert_sql = text("""
                INSERT INTO stock_table_tw (
                    `index`, `有價證卷代號`, `有價證卷名稱`, `國際證卷辨識號碼(ISIN Code)`,
                    `上市日`, `市場別`, `產業別`, `CFI Code`, `備註`
                ) VALUES (
                    :row_idx, :sym, :name, :isin, :listed_date, :market_type, :industry, :cfi_code, :note
                )
            """)
            payload = []
            for offset, row in enumerate(clean_df.to_dict("records")):
                payload.append({
                    "row_idx": start_idx + offset,
                    "sym": row["有價證卷代號"],
                    "name": row["有價證卷名稱"],
                    "isin": row["國際證卷辨識號碼(ISIN Code)"],
                    "listed_date": row["上市日"],
                    "market_type": row["市場別"],
                    "industry": row["產業別"],
                    "cfi_code": row["CFI Code"],
                    "note": row["備註"],
                })

            for idx in range(0, len(payload), 200):
                conn.execute(insert_sql, payload[idx:idx + 200])

        logger.info(f"stock_table_tw 詳細清單更新完成：寫入 {len(payload)} 筆")
        return len(payload)

    def save_sentiment_embeddings(self, symbol: str, daily_embeddings: Dict[Any, Any]) -> None:
        """儲存語義向量到快取表 (Stock Sentiment Embeddings)"""
        if not daily_embeddings:
            return

        import numpy as np
        sql = """
            INSERT INTO stock_sentiment_embeddings (symbol, date, embedding_vector)
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE embedding_vector = VALUES(embedding_vector)
        """

        data_list = []
        for d, emb in daily_embeddings.items():
            if isinstance(emb, np.ndarray):
                # Convert to float32 to save space and ensure consistency
                # 768 * 4 bytes = 3072 bytes
                binary_data = emb.astype(np.float32).tobytes()
                data_list.append((str(symbol), str(d), binary_data))

        if not data_list:
            return

        with self.engine.begin() as conn:
            try:
                conn.exec_driver_sql(sql, data_list)
                logger.info(f"成功快取 {symbol} 的 {len(data_list)} 筆語義向量")
            except Exception as e:
                logger.error(f"快取語義向量失敗 ({symbol}): {e}")

    def get_sentiment_embeddings(self, symbol: str, start_date: str, end_date: str) -> Dict[str, Any]:
        """從快取表讀取特定範圍的語義向量"""
        import numpy as np
        # Explicitly conversion to string for SQL safety
        sql = "SELECT date, embedding_vector FROM stock_sentiment_embeddings WHERE symbol = :sym AND date >= :start AND date <= :end"

        results = {}
        try:
            with self.engine.connect() as conn:
                res = conn.execute(text(sql), {"sym": str(symbol), "start": str(start_date), "end": str(end_date)}).fetchall()
                for row in res:
                    # row[0] might be a datetime.date object
                    d_obj = row[0]
                    d_str = d_obj.strftime('%Y-%m-%d') if hasattr(d_obj, 'strftime') else str(d_obj)
                    results[d_str] = np.frombuffer(row[1], dtype=np.float32)
            return results
        except Exception as e:
            logger.error(f"讀取語義向量快取失敗 ({symbol}): {e}")
            return {}

    def get_industry_investor_summary(self, days: int) -> pd.DataFrame:
        """
        獲取台灣股市個股近 days 天的籌碼與價格統計資訊，用於產業資金流向分析與多頭個股評分。
        """
        days_int = max(1, int(days))
        summary_cache_key = f"industry_inv_summary_v2_{days_int}"
        if days_int <= 30:
            try:
                from django.core.cache import cache
                cached_sum = self._cache_payload_to_df(cache.get(summary_cache_key))
                if cached_sum is not None and not cached_sum.empty:
                    return cached_sum.copy()
            except Exception:
                pass

        try:
            # 1. 取得最近的交易日期（過濾異常舊年份並合併新舊表）
            df_investor = self.get_latest_investor_data(days=days_int)
            if df_investor.empty:
                return pd.DataFrame()

            df_investor['date_str'] = df_investor['日期'].astype(str).str.replace('/', '-', regex=False)
            recent_dates_str = sorted(df_investor['date_str'].unique().tolist(), reverse=True)[:days_int]
            if not recent_dates_str:
                return pd.DataFrame()

            # 3. 讀取產業別對照資料
            df_table_tw = pd.read_sql(
                text("SELECT 有價證卷代號 AS symbol, 產業別 AS industry FROM stock_table_tw"),
                con=self.engine
            )

            # 4. 讀取歷史股價資料 (已限制日期範圍)
            df_cost = pd.read_sql(
                text("SELECT number, Date, Close, Volume FROM stock_cost WHERE Date IN :dates").bindparams(
                    bindparam("dates", expanding=True)
                ),
                con=self.engine,
                params={'dates': list(recent_dates_str)}
            )
            if df_cost.empty:
                return pd.DataFrame()
            df_cost['date_str'] = df_cost['Date'].astype(str).str.split(' ').str[0]
            df_cost['symbol_clean'] = df_cost['number'].str.replace('.TWO', '', case=False, regex=False).str.replace('.TW', '', case=False, regex=False)
            df_cost = df_cost.drop(columns=['number'])

            # 5. 讀取融資融券資料 (包含餘額與每日買賣欄位)
            df_margin = pd.read_sql(
                text(
                    "SELECT date, number, margin_purchase, margin_sales, margin_balance, "
                    "short_sale, short_covering, short_balance "
                    "FROM stock_margin_balance WHERE date IN :dates"
                ).bindparams(bindparam("dates", expanding=True)),
                con=self.engine,
                params={'dates': list(recent_dates_str)}
            )
            df_margin['date_str'] = df_margin['date'].astype(str)

            # 建立每檔個股近 30 日內最新一筆有效融資融券資料庫快照 (利用複合主鍵日期前綴避免全表掃描)
            df_margin_latest_all = pd.read_sql(
                text("""
                    SELECT m.number, m.margin_purchase, m.margin_sales, m.margin_balance,
                           m.short_sale, m.short_covering, m.short_balance
                    FROM stock_margin_balance m
                    INNER JOIN (
                        SELECT number, MAX(date) as max_date
                        FROM stock_margin_balance
                        WHERE date >= DATE_SUB((SELECT MAX(date) FROM stock_margin_balance), INTERVAL 30 DAY)
                        GROUP BY number
                    ) latest ON m.number = latest.number AND m.date = latest.max_date
                """),
                con=self.engine
            )
            latest_margin_map = df_margin_latest_all.set_index('number')

            # 6. 在 Pandas 中進行合併 (避免資料庫無索引導致 full table JOIN 效能瓶頸)
            df_merged = pd.merge(df_investor, df_table_tw, left_on='number', right_on='symbol', how='inner')
            df_merged = pd.merge(df_merged, df_cost, left_on=['number', 'date_str'], right_on=['symbol_clean', 'date_str'], how='inner')
            df_merged = pd.merge(df_merged, df_margin.drop(columns=['date']), left_on=['number', 'date_str'], right_on=['number', 'date_str'], how='left')

            if df_merged.empty:
                return pd.DataFrame()

            # 7. 資料轉型與清洗
            from stock_Django.stock_utils import StockUtils
            industry_col = df_merged['industry'].copy()
            date_str_col = df_merged['date_str'].copy()

            df_merged = StockUtils.transfer_numeric(df_merged)
            df_merged['industry'] = industry_col
            df_merged['date_str'] = date_str_col

            # 8. 排序並計算時間序列指標
            df_sorted = df_merged.sort_values(by=['number', 'date_str'], ascending=True)

            # 計算連續買超與連續賣超天數 (三大法人買賣超股數 > 0 或 < 0)
            def calc_consecutive_buys(series):
                count = 0
                for val in reversed(series.tolist()):
                    if val > 0:
                        count += 1
                    else:
                        break
                return count

            def calc_consecutive_sells(series):
                count = 0
                for val in reversed(series.tolist()):
                    if val < 0:
                        count += 1
                    else:
                        break
                return count

            consec_buys = df_sorted.groupby('number')['三大法人買賣超股數'].apply(calc_consecutive_buys)
            consec_sells = df_sorted.groupby('number')['三大法人買賣超股數'].apply(calc_consecutive_sells)

            # 計算資券變動 (有效多日首尾差額 + 當日融資淨買賣降級演算法)
            def get_margin_metrics(num, group):
                valid_m = group[group['margin_balance'] > 0]
                if len(valid_m) >= 2:
                    m_change = float(valid_m['margin_balance'].iloc[-1] - valid_m['margin_balance'].iloc[0])
                elif num in latest_margin_map.index:
                    row = latest_margin_map.loc[num]
                    m_pur = float(row.get('margin_purchase', 0)) if pd.notna(row.get('margin_purchase')) else 0.0
                    m_sal = float(row.get('margin_sales', 0)) if pd.notna(row.get('margin_sales')) else 0.0
                    m_change = float(m_pur - m_sal)
                else:
                    m_change = 0.0

                valid_s = group[group['short_balance'] > 0]
                if len(valid_s) >= 2:
                    s_change = float(valid_s['short_balance'].iloc[-1] - valid_s['short_balance'].iloc[0])
                elif num in latest_margin_map.index:
                    row = latest_margin_map.loc[num]
                    s_sale = float(row.get('short_sale', 0)) if pd.notna(row.get('short_sale')) else 0.0
                    s_cov = float(row.get('short_covering', 0)) if pd.notna(row.get('short_covering')) else 0.0
                    s_change = float(s_sale - s_cov)
                else:
                    s_change = 0.0

                return m_change, s_change

            margin_changes = {}
            short_changes = {}
            for num, g in df_sorted.groupby('number'):
                mc, sc = get_margin_metrics(num, g)
                margin_changes[num] = mc
                short_changes[num] = sc

            # 計算期間法人買賣超總金額 (三大法人買賣超股數 * Close / 1000)
            df_sorted['net_flow'] = df_sorted['三大法人買賣超股數'] * df_sorted['Close'] / 1000
            df_sorted['volume_value'] = df_sorted['Volume'] * df_sorted['Close']

            net_flow_sum = df_sorted.groupby('number')['net_flow'].sum()
            volume_value_sum = df_sorted.groupby('number')['volume_value'].sum()
            total_net_buy = df_sorted.groupby('number')['三大法人買賣超股數'].sum()
            total_volume = df_sorted.groupby('number')['Volume'].sum()

            # 取最後一天的股價與基本資料
            latest_rows = df_sorted.groupby('number').last().copy().reset_index()

            # 替換為累計與衍生欄位 (使用 .map 確保索引安全對齊，防範 NaN)
            latest_rows['consec_buys'] = latest_rows['number'].map(consec_buys).fillna(0).astype(int)
            latest_rows['consec_sells'] = latest_rows['number'].map(consec_sells).fillna(0).astype(int)
            latest_rows['margin_change'] = latest_rows['number'].map(margin_changes).fillna(0.0)
            latest_rows['short_change'] = latest_rows['number'].map(short_changes).fillna(0.0)
            latest_rows['accum_net_flow'] = latest_rows['number'].map(net_flow_sum).fillna(0.0)
            latest_rows['accum_volume_value'] = latest_rows['number'].map(volume_value_sum).fillna(0.0)
            latest_rows['total_net_buy'] = latest_rows['number'].map(total_net_buy).fillna(0.0)
            latest_rows['total_volume'] = latest_rows['number'].map(total_volume).fillna(0.0)

            if days_int <= 30 and not latest_rows.empty:
                try:
                    from django.core.cache import cache
                    cache.set(summary_cache_key, self._df_to_cache_payload(latest_rows), 300)
                except Exception:
                    pass

            return latest_rows

        except Exception as e:
            logger.error(f"get_industry_investor_summary 執行失敗: {e}")
            return pd.DataFrame()

    def init_stock_splits_table(self) -> None:
        """建立 stock_splits 資料表與 stock_sync_log 負快取紀錄表（若不存在）"""
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS stock_splits (
            id INT AUTO_INCREMENT PRIMARY KEY,
            ticker VARCHAR(20) NOT NULL COMMENT '股票代號 (如 AAPL, 2330.TW)',
            split_date DATE NOT NULL COMMENT '分割生效日',
            split_ratio DECIMAL(10, 6) NOT NULL COMMENT '分割比例 (例如 2.0 代表 1 拆 2, 10.0 代表 1 拆 10)',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            UNIQUE KEY `uk_ticker_date` (ticker, split_date)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

        CREATE TABLE IF NOT EXISTS stock_sync_log (
            ticker VARCHAR(20) NOT NULL,
            sync_type VARCHAR(20) NOT NULL DEFAULT 'splits',
            last_checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            PRIMARY KEY (ticker, sync_type)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
        try:
            with self.engine.begin() as conn:
                for statement in create_table_sql.strip().split(';'):
                    if statement.strip():
                        conn.execute(text(statement.strip()))
            logger.info("成功驗證/建立 stock_splits 與 stock_sync_log 表格")
        except Exception as e:
            logger.error(f"建立 stock_splits 表格失敗: {e}")

    def update_sync_log(self, ticker: str, sync_type: str = 'splits') -> None:
        """更新指定 ticker 與同步類型的最後檢查時間 (負快取戳記)"""
        self.init_stock_splits_table()
        safe_ticker = str(ticker).strip().upper()
        if not safe_ticker:
            return

        sql = """
        INSERT INTO stock_sync_log (ticker, sync_type, last_checked_at)
        VALUES (:ticker, :sync_type, CURRENT_TIMESTAMP)
        ON DUPLICATE KEY UPDATE last_checked_at = CURRENT_TIMESTAMP
        """
        try:
            with self.engine.begin() as conn:
                conn.execute(text(sql), {"ticker": safe_ticker, "sync_type": sync_type})
        except Exception as e:
            logger.error(f"更新 {safe_ticker} sync_log 失敗: {e}")

    def get_sync_last_checked(self, ticker: str, sync_type: str = 'splits'):
        """獲取指定 ticker 與同步類型的最後檢查時間 (供 7 天 TTL 快取判定，包含無分割股票)"""
        self.init_stock_splits_table()
        safe_ticker = str(ticker).strip().upper()
        if not safe_ticker:
            return None

        sql = "SELECT last_checked_at FROM stock_sync_log WHERE ticker = :ticker AND sync_type = :sync_type"
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql), {"ticker": safe_ticker, "sync_type": sync_type}).fetchone()
                if result and result[0]:
                    return pd.to_datetime(result[0])
            return None
        except Exception as e:
            logger.error(f"查詢 {safe_ticker} sync_log 失敗: {e}")
            return None

    def get_stock_splits(self, ticker: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """查詢指定股票在日期區間內的分割記錄，並將 split_date 轉為 ISO 字串避免 JSON 序列化失敗。"""
        self.init_stock_splits_table()
        safe_ticker = str(ticker).strip().upper()
        if not safe_ticker:
            return pd.DataFrame()

        where_clauses = ["ticker = :ticker"]
        params = {"ticker": safe_ticker}

        if start_date:
            where_clauses.append("split_date >= :start_date")
            params["start_date"] = str(start_date).split(' ')[0]

        if end_date:
            where_clauses.append("split_date <= :end_date")
            params["end_date"] = str(end_date).split(' ')[0]

        where_stmt = " AND ".join(where_clauses)
        sql = f"SELECT ticker, split_date, split_ratio, updated_at FROM stock_splits WHERE {where_stmt} ORDER BY split_date ASC"

        try:
            with self.engine.connect() as conn:
                df = pd.read_sql(text(sql), con=conn, params=params)

            if not df.empty:
                # 強制轉換 split_date 與 updated_at 為 ISO 格式字串，確保 JSON 序列化安全性
                df['split_date'] = pd.to_datetime(df['split_date']).dt.strftime('%Y-%m-%d')
                if 'updated_at' in df.columns:
                    df['updated_at'] = pd.to_datetime(df['updated_at']).dt.strftime('%Y-%m-%d %H:%M:%S')
                df['split_ratio'] = df['split_ratio'].astype(float)
            return df
        except Exception as e:
            logger.error(f"查詢 {safe_ticker} 股票分割失敗: {e}")
            return pd.DataFrame()

    def upsert_stock_splits(self, ticker: str, splits_df: pd.DataFrame) -> None:
        """批次更新或插入股票分割紀錄，並同步更新 stock_sync_log 時間戳。"""
        safe_ticker = str(ticker).strip().upper()
        if not safe_ticker:
            return

        self.init_stock_splits_table()
        # 一律更新 sync_log (確保負快取生效)
        self.update_sync_log(safe_ticker, 'splits')

        if splits_df is None or splits_df.empty:
            return

        insert_sql = """
        INSERT INTO stock_splits (ticker, split_date, split_ratio)
        VALUES (:ticker, :split_date, :split_ratio)
        ON DUPLICATE KEY UPDATE
            split_ratio = VALUES(split_ratio),
            updated_at = CURRENT_TIMESTAMP
        """

        records = []
        for _, row in splits_df.iterrows():
            d_val = row.get('split_date')
            r_val = row.get('split_ratio')
            if pd.isna(d_val) or pd.isna(r_val):
                continue

            # 格式化日期字串為 YYYY-MM-DD
            d_str = pd.to_datetime(d_val).strftime('%Y-%m-%d')
            records.append({
                "ticker": safe_ticker,
                "split_date": d_str,
                "split_ratio": float(r_val)
            })

        if not records:
            return

        try:
            with self.engine.begin() as conn:
                conn.execute(text(insert_sql), records)
            logger.info(f"成功更新 {safe_ticker} 的 {len(records)} 筆股票分割記錄")
        except Exception as e:
            logger.error(f"寫入 {safe_ticker} 股票分割記錄失敗: {e}")

    def get_splits_last_updated(self, ticker: str):
        """獲取指定 ticker 股票分割記錄的最後更新時間 (相容既有介面，回退調用 get_sync_last_checked)"""
        return self.get_sync_last_checked(ticker, 'splits')


