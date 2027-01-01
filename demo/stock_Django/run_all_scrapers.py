import time
import logging
from datetime import datetime
import pandas as pd
from sqlalchemy import text
from mySQL_OP import OP_Fun
from scraper_us import get_us_stock_list, scrape_us_financials, SEC_HEADERS
from scraper_tw_pw import scrape_tw_financials_playwright
from scraper_utils import smart_delay

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _dynamic_history_year_bounds() -> tuple[int, int]:
    """動態計算回補起迄年份（1 至 3 月額外往前緩衝 1 年以確保具備 5 年完整財報視窗）。"""
    now = datetime.now()
    cur_year = now.year
    start_year = cur_year - (6 if now.month < 4 else 5)
    return start_year, cur_year


def populate_us_data(limit=None):
    """自動化抓取活躍美股普通股財報 (動態 5 年以上視窗)。"""
    op = OP_Fun()
    logger.info("Starting US Data Population...")

    # 1. 更新股票清單並僅保留活躍普通股，排除權證、單位與衍生代碼
    us_stocks = get_us_stock_list()
    if not us_stocks.empty:
        op.upsert_stocks_info(us_stocks, market='us')
        us_stocks = us_stocks[(us_stocks['status'] == 'active') & (us_stocks['asset_type'] == 'stock')]

    stocks_to_process = us_stocks if limit is None else us_stocks.head(limit)
    start_year, _ = _dynamic_history_year_bounds()

    for idx, row in stocks_to_process.iterrows():
        symbol = str(row['symbol'])
        cik = str(row['cik'])

        # 檢查是否已有足夠資料 (斷點續傳)
        with op.engine.connect() as conn:
            check = conn.execute(
                text("SELECT COUNT(*) FROM financial_raw_us WHERE symbol = :s AND year >= :y"),
                {"s": symbol, "y": start_year},
            ).scalar()
            if check > 500:
                logger.info(f"Skipping {symbol}, data already exists.")
                continue

        logger.info(f"Scraping US stock {symbol} ({int(idx)+1}/{len(stocks_to_process)})...")
        df = scrape_us_financials(symbol, cik)
        if not df.empty:
            df_filtered = df[df['year'] >= start_year]
            op.bulk_upsert_raw_financials(df_filtered, market='us')
            logger.info(f"Successfully uploaded {len(df_filtered)} items.")

        time.sleep(0.15)  # SEC Rate Limit


def populate_tw_data(limit=None):
    """自動化抓取活躍台股正規股／創新板財報 (動態 5 年以上視窗)。"""
    op = OP_Fun()
    logger.info("Starting TW Data Population...")

    with op.engine.connect() as conn:
        tw_stocks = pd.read_sql(
            text("SELECT symbol FROM stocks_tw WHERE status = 'active' AND asset_type IN ('stock', 'innovation') ORDER BY symbol"),
            conn,
        )

    stocks_to_process = tw_stocks if limit is None else tw_stocks.head(limit)
    start_year, end_year = _dynamic_history_year_bounds()

    for idx, sym_row in stocks_to_process.iterrows():
        symbol = str(sym_row['symbol']).strip()

        for year in range(start_year, end_year + 1):
            for quarter in range(1, 5):
                with op.engine.connect() as conn:
                    check = conn.execute(
                        text("SELECT id FROM financial_raw_tw WHERE symbol = :s AND year = :y AND quarter = :q LIMIT 1"),
                        {"s": symbol, "y": year, "q": quarter},
                    ).fetchone()
                    if check:
                        continue

                logger.info(f"Scraping TW stock {symbol} {year}Q{quarter}...")
                df = scrape_tw_financials_playwright(symbol, year, quarter)
                if not df.empty:
                    op.bulk_upsert_raw_financials(df, market='tw')
                    logger.info("Done.")

                smart_delay(10, 20)

if __name__ == "__main__":
    # 範例：抓取前 5 支美股與前 2 支台股
    populate_us_data(limit=None)
    # 台股較慢，範例僅跑 1 支
    populate_tw_data(limit=None)
