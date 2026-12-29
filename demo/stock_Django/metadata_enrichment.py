import random
import time
import yfinance as yf
import pandas as pd
import logging
from sqlalchemy import text
from stock_Django.mySQL_OP import OP_Fun
from stock_Django.http_security import (
    create_secure_curl_session,
    is_yfinance_cooldown_active,
    redact_error_summary,
    trigger_yfinance_cooldown,
    validate_ticker_symbol,
)

logger = logging.getLogger(__name__)


class MetadataEnricher:
    def __init__(self):
        self.sql_op = OP_Fun()
        self.yf_session = create_secure_curl_session()
        self._init_db_table()

    def _init_db_table(self):
        """建立 stock_metadata 資料表"""
        with self.sql_op.engine.begin() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS stock_metadata (
                    symbol VARCHAR(20) PRIMARY KEY,
                    sector VARCHAR(100),
                    industry VARCHAR(100),
                    market_cap BIGINT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """))
            logger.info("Checked/Created stock_metadata table.")

    def enrich_us_stocks(self, limit: int = 50) -> dict:
        """從活躍美股清單 stocks_us 挑選缺漏或過期標的，限速分批補全 stock_metadata。"""
        safe_limit = max(1, min(int(limit or 50), 300))
        summary = {"targets": 0, "updated": 0, "circuit_open": False}

        if is_yfinance_cooldown_active():
            logger.warning("[Metadata] 偵測到全域 yfinance 429 冷卻旗標，本次略過美股 metadata 補充。")
            summary["circuit_open"] = True
            return summary

        query = """
            SELECT u.symbol
            FROM stocks_us u
            LEFT JOIN stock_metadata m ON m.symbol = u.symbol
            WHERE u.status = 'active'
              AND u.asset_type = 'stock'
              AND (m.symbol IS NULL OR m.sector IS NULL OR m.sector = '' OR m.last_updated < NOW() - INTERVAL 30 DAY)
            ORDER BY COALESCE(m.last_updated, '1970-01-01') ASC, u.symbol ASC
            LIMIT :lim
        """
        with self.sql_op.engine.connect() as conn:
            rows = conn.execute(text(query), {"lim": safe_limit}).fetchall()

        symbols = [str(r[0]).strip().upper() for r in rows if r and r[0]]
        summary["targets"] = len(symbols)
        if not symbols:
            logger.info("No stale active US stocks require metadata enrichment.")
            return summary

        logger.info(f"Starting enrichment for {len(symbols)} active US stocks...")
        batch_rows = []
        consecutive_429 = 0

        for symbol in symbols:
            try:
                clean_sym = validate_ticker_symbol(symbol)
                ticker = yf.Ticker(clean_sym, session=self.yf_session)
                info = ticker.info or {}
                mcap = info.get('marketCap') or 0
                try:
                    mcap_int = max(0, int(mcap))
                except (TypeError, ValueError):
                    mcap_int = 0

                batch_rows.append({
                    'symbol': clean_sym,
                    'sector': str(info.get('sector') or 'Unknown')[:100],
                    'industry': str(info.get('industry') or 'Unknown')[:100],
                    'market_cap': mcap_int,
                })
                consecutive_429 = 0

                if len(batch_rows) >= 20:
                    self._upsert_metadata_batch(batch_rows)
                    summary["updated"] += len(batch_rows)
                    batch_rows.clear()
            except Exception as e:
                err_msg = str(e).lower()
                if "429" in err_msg or "too many requests" in err_msg:
                    consecutive_429 += 1
                    if consecutive_429 >= 3:
                        trigger_yfinance_cooldown(ttl_seconds=300, reason="metadata_429")
                        summary["circuit_open"] = True
                        logger.warning("[Metadata] 連續遭遇 HTTP 429，啟動 Redis 全域熔斷並提早結束批次。")
                        break
                logger.warning(f"Failed to enrich {symbol}: {redact_error_summary(e)}")

            time.sleep(random.uniform(0.6, 1.2))

        if batch_rows:
            self._upsert_metadata_batch(batch_rows)
            summary["updated"] += len(batch_rows)

        return summary

    def _upsert_metadata_batch(self, rows: list) -> None:
        """批次參數化寫入 stock_metadata。"""
        if not rows:
            return
        with self.sql_op.engine.begin() as conn:
            sql = text("""
                INSERT INTO stock_metadata (symbol, sector, industry, market_cap)
                VALUES (:symbol, :sector, :industry, :market_cap)
                ON DUPLICATE KEY UPDATE
                    sector = VALUES(sector),
                    industry = VALUES(industry),
                    market_cap = VALUES(market_cap)
            """)
            conn.execute(sql, rows)

    def _upsert_metadata(self, data):
        """相容單筆更新或插入 Metadata"""
        self._upsert_metadata_batch([data])


if __name__ == "__main__":
    enricher = MetadataEnricher()
    enricher.enrich_us_stocks(limit=10)
