"""
data_freshness.py — Check whether MySQL data is stale and trigger updates.

Priority (as instructed):
1. OHLCV → stock_cost.py (StockCostManager)
2. TW Investor/Chips → stock_investor.py (StockInvestorManager via Selenium)
3. US Institutional → stock_investor_us.py (Stockzoa + yfinance fallback)
4. Financial ratios → yfinance (last resort)
"""

import logging
import threading
import pandas as pd
from datetime import datetime, date, timedelta
from sqlalchemy import text
import time

logger = logging.getLogger(__name__)

# In-memory progress tracker {ticker: {status, progress, message}}
_refresh_status: dict = {}
_refresh_lock = threading.Lock()


def get_refresh_status(ticker: str) -> dict:
    with _refresh_lock:
        return _refresh_status.get(ticker.upper(), {'status': 'idle', 'progress': 0, 'message': ''})


def _set_status(ticker: str, status: str, progress: int, message: str):
    with _refresh_lock:
        _refresh_status[ticker.upper()] = {
            'status': status,
            'progress': progress,
            'message': message,
            'timestamp': datetime.now().isoformat(),
            'timestamp_ms': int(time.time() * 1000)
        }


def _news_status_key(ticker: str) -> str:
    """產生新聞專用的狀態追蹤 key，避免與 OHLCV/法人狀態衝突。"""
    return f"{ticker.upper()}_NEWS"


def get_news_refresh_status(ticker: str) -> dict:
    """
    取得新聞專用更新狀態。
    自動清除超過 10 分鐘的 zombie running 狀態。
    """
    news_key = _news_status_key(ticker)
    with _refresh_lock:
        status = _refresh_status.get(news_key, {'status': 'idle', 'progress': 0, 'message': ''})
        # 自動清除超過 10 分鐘仍為 running 的 zombie 狀態
        if status.get('status') == 'running':
            ts_ms = status.get('timestamp_ms', 0)
            if ts_ms and (int(time.time() * 1000) - ts_ms) > 600_000:
                logger.warning(f"[Zombie] 自動清除 {news_key} 的 zombie running 狀態 (超過 10 分鐘)")
                status = {
                    'status': 'error',
                    'progress': 0,
                    'message': '❌ 更新逾時，已自動重置',
                    'timestamp': datetime.now().isoformat(),
                    'timestamp_ms': int(time.time() * 1000)
                }
                _refresh_status[news_key] = status
        return dict(status)


def check_ohlcv_freshness(engine, ticker: str, is_tw: bool) -> tuple[bool, str | None]:
    """
    Returns (is_fresh, last_date_str).
    is_fresh = True if last date >= yesterday (accounting for weekends).
    """
    table = 'stock_cost' if is_tw else 'stock_cost_us'
    try:
        with engine.connect() as conn:
            result = conn.execute(
                text(f"SELECT MAX(Date) FROM {table} WHERE number = :num"),
                {'num': ticker}
            ).fetchone()
            if result and result[0]:
                # 統一轉換為 datetime.date，避免 datetime.datetime vs date 型別衝突
                raw = result[0]
                if hasattr(raw, 'date'):
                    last_date = raw.date() if callable(raw.date) else raw
                elif isinstance(raw, str):
                    last_date = pd.to_datetime(raw).date()
                else:
                    last_date = raw
                # Business days: fresh if last date >= last weekday
                today = date.today()
                days_back = 1
                while (today - timedelta(days=days_back)).weekday() >= 5:
                    days_back += 1
                last_biz_day = today - timedelta(days=days_back)
                return last_date >= last_biz_day, str(last_date)
    except Exception as e:
        logger.warning(f"OHLCV freshness check failed for {ticker}: {e}")
    return False, None


def _get_taipei_now() -> datetime:
    """取得台灣標準時間 (Asia/Taipei, UTC+8) 之當前時間，避免容器 UTC 時區造成盤後判斷偏差。"""
    from datetime import timezone
    return datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)


def resolve_is_otc(engine, ticker: str) -> bool:
    """
    依資料庫 stocks_tw 與 stock_table_tw 精確判斷台股代號是否為上櫃 (OTC) 股票，
    取代過往錯誤以字首 '34568' 猜測導致上市股 (如 4755.TW, 3008.TW) 誤觸發 TPEx 爬蟲之問題。
    """
    raw = str(ticker or "").strip().upper()
    if raw.endswith(".TWO"):
        return True
    clean_sym = raw.replace(".TWO", "").replace(".TW", "").strip()
    if not clean_sym:
        return False

    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT market FROM stocks_tw WHERE symbol = :sym LIMIT 1"),
                {"sym": clean_sym},
            ).fetchone()
            if row and row[0]:
                mkt = str(row[0]).strip().lower()
                if mkt in ("otc", "two", "tpex", "上櫃"):
                    return True
                if mkt in ("sii", "tw", "twse", "上市"):
                    return False

            row2 = conn.execute(
                text("SELECT `市場別` FROM stock_table_tw WHERE `有價證卷代號` = :sym LIMIT 1"),
                {"sym": clean_sym},
            ).fetchone()
            if row2 and row2[0]:
                mkt2 = str(row2[0]).strip()
                if "上櫃" in mkt2 or "OTC" in mkt2.upper():
                    return True
                if "上市" in mkt2:
                    return False
    except Exception as e:
        logger.warning(f"resolve_is_otc DB lookup failed for {ticker}: {e}")

    return raw.endswith(".TWO")


def invalidate_chip_caches(ticker: str | None = None) -> None:
    """
    當籌碼或融資融券資料背景更新完成後，配合短時互斥鎖安全清理對應之 Redis 快取，
    防止 StockService 或 /chips/ 產業資金流向長時間鎖定舊版快取結果。
    """
    try:
        from django.core.cache import cache
        lock_key = f"chip_cache_inv_lock:{(ticker or 'ALL').upper()}"
        if not cache.add(lock_key, "1", timeout=3):
            return
        try:
            common_days = (5, 10, 15, 20, 30, 60, 90, 120, 180, 250, 365)
            if ticker:
                raw = str(ticker).strip().upper()
                clean = raw.replace(".TWO", "").replace(".TW", "").strip()
                variants = {raw, clean, f"{clean}.TW", f"{clean}.TWO"}
                keys_to_del = [f"stock_data_{v}_{d}" for v in variants if v for d in common_days]
                cache.delete_many(keys_to_del)

            # 同步清除產業資金流向與籌碼雙表聚合快取
            ind_keys = [
                f"industry_flow_{d}_{w1:.2f}_{w2:.2f}_{w3:.2f}"
                for d in (1, 5, 10, 20, 30)
                for (w1, w2, w3) in ((0.50, 0.30, 0.20), (0.33, 0.33, 0.34))
            ]
            agg_keys = (
                ["chips_ssr_tw_overview_v2"]
                + [f"investor_latest_df_v2_{d}" for d in (1, 5, 10, 15, 20, 30)]
                + [f"industry_inv_summary_v2_{d}" for d in (1, 5, 10, 15, 20, 30)]
            )
            cache.delete_many(ind_keys + agg_keys)
        finally:
            cache.delete(lock_key)
    except Exception as e:
        logger.debug(f"invalidate_chip_caches skipped: {e}")


def check_investor_freshness(engine, ticker: str, is_tw: bool) -> tuple[bool, str | None]:
    """Check if investor/chip data is fresh. Prioritizes stock_investor_tw and falls back to stock_investor."""
    clean_sym = ticker.upper().replace('.TWO', '').replace('.TW', '').strip()
    try:
        with engine.connect() as conn:
            if is_tw:
                r_new = conn.execute(
                    text("SELECT MAX(date) FROM stock_investor_tw WHERE number = :num"),
                    {'num': clean_sym}
                ).fetchone()
                r_old = conn.execute(
                    text("SELECT MAX(date) FROM stock_investor WHERE number = :num AND date >= '1990-01-01'"),
                    {'num': clean_sym}
                ).fetchone()

                cand_dates = []
                for r in (r_new, r_old):
                    if r and r[0]:
                        d_obj = r[0] if isinstance(r[0], date) else pd.Timestamp(r[0]).date()
                        cand_dates.append(d_obj)
                # 若新表明顯落後舊表（例如尚未回填），視為需觸發回填同步
                if r_new and r_new[0] and r_old and r_old[0]:
                    d_n = r_new[0] if isinstance(r_new[0], date) else pd.Timestamp(r_new[0]).date()
                    d_o = r_old[0] if isinstance(r_old[0], date) else pd.Timestamp(r_old[0]).date()
                    if d_n < d_o:
                        return False, str(d_n)
                last_date = max(cand_dates) if cand_dates else None
            else:
                result = conn.execute(
                    text("SELECT MAX(date) FROM stock_investor_us WHERE ticker = :num"),
                    {'num': ticker.upper()}
                ).fetchone()
                last_date = (result[0] if isinstance(result[0], date) else pd.Timestamp(result[0]).date()) if (result and result[0]) else None

            if last_date:
                now_tpe = _get_taipei_now()
                today_tpe = now_tpe.date()
                if is_tw:
                    # 台灣盤後三大法人約於交易日 16:30~17:00 後公布
                    ref_day = today_tpe if (today_tpe.weekday() < 5 and now_tpe.hour >= 17) else (today_tpe - timedelta(days=1))
                    while ref_day.weekday() >= 5:
                        ref_day -= timedelta(days=1)
                    return last_date >= ref_day, str(last_date)
                else:
                    is_fresh = (today_tpe - last_date) < timedelta(days=90)
                    return is_fresh, str(last_date)
    except Exception as e:
        logger.warning(f"Investor freshness check failed ({ticker}, tw={is_tw}): {e}")
    return False, None


def check_news_freshness(ticker: str) -> bool:
    """
    Check if news for a ticker is fresh (last news >= last business day).
    動態計算上一個工作日，正確處理週末。
    """
    from stock_Django.news_excel import NewsExcelManager
    try:
        mgr = NewsExcelManager()
        latest_date_str = mgr.get_latest_date(ticker)
        if not latest_date_str:
            return False

        latest_date = datetime.strptime(latest_date_str, '%Y-%m-%d').date()
        today = date.today()

        # 動態計算上一個工作日（跳過週六日）
        days_back = 1
        while (today - timedelta(days=days_back)).weekday() >= 5:
            days_back += 1
        last_biz_day = today - timedelta(days=days_back)

        return latest_date >= last_biz_day
    except Exception as e:
        logger.warning(f"News freshness check failed for {ticker}: {e}")
        return False


def refresh_data_background(ticker: str, is_tw: bool):
    """
    Background thread: refresh all stale data for a given ticker.
    Updates _refresh_status progressively.
    """
    import pandas as pd
    from stock_Django.mySQL_OP import OP_Fun

    ticker = ticker.upper()
    clean_ticker = ticker.replace('.TWO', '').replace('.TW', '').strip()
    _set_status(ticker, 'running', 0, '開始更新資料...')
    sql = OP_Fun()

    try:
        # --- Step 1: OHLCV (30%) ---
        _set_status(ticker, 'running', 5, f'正在更新 {ticker} 股價...')
        try:
            from stock_Django.stock_cost import StockCostManager
            mgr = StockCostManager()
            mgr.update_single_ticker(ticker)
            _set_status(ticker, 'running', 30, f'✅ 股價更新完成')
        except Exception as e:
            logger.error(f"OHLCV refresh error for {ticker}: {e}")
            _set_status(ticker, 'running', 30, f'⚠️ OHLCV 更新失敗: {e}')

        # --- Step 2: Investor/Chip data (70%) ---
        _set_status(ticker, 'running', 35, '正在更新法人買賣超與融資融券資料...')
        try:
            if is_tw:
                is_otc = resolve_is_otc(sql.engine, ticker)
                if is_otc:
                    from stock_Django.stock_investor_tpex import TPExInvestorManager
                    tpex_mgr = TPExInvestorManager()
                    tpex_mgr.update_tpex_investor(days_back=10)
                    _set_status(ticker, 'running', 70, '台股上櫃三大法人與資券資料更新完成')
                else:
                    from stock_Django.stock_investor import StockInvestorManager
                    from stock_Django.sync_margin_cli import fetch_twse_margin, save_margin_data_to_db
                    inv_mgr = StockInvestorManager()
                    inv_mgr.update_investor_data()
                    margin_rows = fetch_twse_margin()
                    if margin_rows:
                        save_margin_data_to_db(margin_rows)
                    _set_status(ticker, 'running', 70, '台股上市三大法人與資券資料更新完成')
            else:
                from stock_Django.stock_investor_us import USStockInvestorManager
                us_mgr = USStockInvestorManager()
                us_mgr.update_investor_db([ticker])
                _set_status(ticker, 'running', 70, '美股法人持股更新完成')
        except Exception as e:
            logger.error(f"Investor refresh error for {ticker}: {e}")
            _set_status(ticker, 'running', 70, f'法人資料更新失敗: {e}')

        # --- Step 3: Financial Data (90%) ---
        _set_status(ticker, 'running', 75, '正在更新財報基本面資料 (DB-First)...')
        try:
            import concurrent.futures
            from valuation.services.financial_data import FinancialDataLoader
            loader = FinancialDataLoader(ticker)
            # Use executor with timeout to prevent hanging on slow scrapers (Playwright)
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(loader.ensure_data_freshness_sync)
                try:
                    future.result(timeout=30) # 30s limit for scraping
                    _set_status(ticker, 'running', 90, '✅ 財報資料更新完成')
                except concurrent.futures.TimeoutError:
                    logger.warning(f"Financial data refresh timed out for {ticker}")
                    _set_status(ticker, 'running', 90, '⚠️ 財報更新逾時 (已跳過)')
        except Exception as e:
            logger.error(f"Financial refresh error for {ticker}: {e}")
            _set_status(ticker, 'running', 90, f'⚠️ 財報更新失敗: {e}')

        invalidate_chip_caches(ticker)
        _investor_cooldown[ticker] = time.time()
        _set_status(ticker, 'done', 100, f'{ticker} 所有資料更新完成')

    except Exception as e:
        logger.error(f"Background refresh failed for {ticker}: {e}")
        _set_status(ticker, 'error', 0, f'❌ 更新錯誤: {e}')


def trigger_refresh_if_stale(ticker: str, is_tw: bool, engine) -> bool:
    """
    Check freshness and trigger background refresh if stale.
    Checks both price (OHLCV) and investor (Chips) data.
    Returns True if refresh was triggered.
    """
    ticker = ticker.upper()

    # Don't re-trigger if already running or within 10-minute per-ticker cooldown (prevents holiday loops)
    current = get_refresh_status(ticker)
    if current.get('status') == 'running':
        return False
    if ticker in _investor_cooldown and (time.time() - _investor_cooldown[ticker]) < 600:
        return False

    ohlcv_fresh, ohlcv_date = check_ohlcv_freshness(engine, ticker, is_tw)
    investor_fresh, inv_date = check_investor_freshness(engine, ticker, is_tw)

    if not ohlcv_fresh or not investor_fresh:
        reason = []
        if not ohlcv_fresh: reason.append(f"OHLCV stale (last: {ohlcv_date})")
        if not investor_fresh: reason.append(f"Investor stale (last: {inv_date})")

        logger.info(f"[Freshness] {ticker} data needs refresh: {', '.join(reason)}. Triggering background refresh.")
        _set_status(ticker, 'running', 1, f'排程更新 {ticker} 籌碼與行情資料...')
        _investor_cooldown[ticker] = time.time()
        thread = threading.Thread(
            target=refresh_data_background,
            args=(ticker, is_tw),
            daemon=True
        )
        thread.start()
        return True

    return False

# Global cooldown tracker
_news_cooldown = {}

def refresh_news_background(ticker: str, market: str, limit: int = 50, en_limit: int = 0):
    """
    Background thread to fetch news from 鉅亨網 (中文) and Finnhub (英文).
    使用新聞專用 status key ({ticker}_NEWS) 避免與 OHLCV/法人狀態衝突。
    """
    import time
    import concurrent.futures
    from stock_Django.news_scraper_cnyes import CnyesScraper
    from stock_Django.news_scraper_en import CnbcCliScraper
    from stock_Django.news_excel import NewsExcelManager

    ticker = ticker.upper()
    news_key = _news_status_key(ticker)
    _set_status(news_key, 'running', 10, f'正在抓取 {ticker} 中/英文最新新聞...')

    start_time = time.time()
    try:
        cnyes_scraper = CnyesScraper()
        cnbc_scraper = CnbcCliScraper()
        news_mgr = NewsExcelManager()

        results = []

        # 1. 抓取中文新聞 (鉅亨網)
        if limit > 0:
            _set_status(news_key, 'running', 15, f'正在從 鉅亨網 抓取 {ticker} 中文新聞 ({limit} 則)...')
            cnyes_results = cnyes_scraper.fetch_news(ticker, market=market, limit=limit)
            if cnyes_results:
                for item in cnyes_results:
                    item['語言'] = 'zh-TW'
                results.extend(cnyes_results)

        # 2. 抓取英文新聞 (CNBC-CLI)
        if en_limit > 0:
            _set_status(news_key, 'running', 35, f'正在從 CNBC 抓取 {ticker} 英文新聞 ({en_limit} 則)...')
            en_results = cnbc_scraper.fetch_news(ticker, limit=en_limit)
            if en_results:
                for item in en_results:
                    item['語言'] = 'en'
                results.extend(en_results)

        if not results:
            elapsed = time.time() - start_time
            _set_status(news_key, 'done', 100,
                        f'✅ {ticker} 抓取完成，未取得任何新新聞，耗時 {elapsed:.2f} 秒')
            logger.info(f"[Freshness] News refresh for {ticker} completed with no new items. Elapsed: {elapsed:.2f}s")
            _news_cooldown[ticker] = time.time()
            return

        # 有新聞資料，進行 AI 強化分析 (雙語)
        _set_status(news_key, 'running', 50,
                    f'成功取得 {len(results)} 則中/英文新聞，開始 AI 情緒與定性分析...')

        from stock_Django.agent_news_analyzer import AgentNewsAnalyzer

        try:
            agent = AgentNewsAnalyzer()
        except Exception as e:
            logger.error(f"Failed to initialize AgentNewsAnalyzer: {e}")
            agent = None

        enhanced_results = []

        if agent:
            for idx, item in enumerate(results):
                # 1. 判斷是否為最近 7 天內的新聞
                item_date_str = item.get('日期', '')
                is_recent = True
                try:
                    item_dt = pd.to_datetime(item_date_str)
                    if (datetime.now() - item_dt).days > 7:
                        is_recent = False
                except Exception as e_dt:
                    logger.warning(f"Failed to parse news date '{item_date_str}': {e_dt}")

                lang_label = item.get('語言', 'zh-TW')
                _set_status(news_key, 'running',
                            50 + int(40 * (idx / len(results))),
                            f'AI 雙語強化分析中 ({idx+1}/{len(results)}) [{lang_label}]...')
                ai_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                try:
                    future = ai_executor.submit(agent.analyze_news, {
                        "title": item.get('標題', ''),
                        "date": item.get('日期', ''),
                        "content": item.get('內容', ''),
                        "link": item.get('連結', ''),
                        "source": item.get('來源', ''),
                        "language": lang_label
                    }, is_recent=is_recent)
                    analysis = future.result(timeout=120)
                    item['正負分析'] = analysis['positive_negative_analysis']
                    item['市場'] = analysis['market']
                    item['信心度'] = f"{analysis['confidence']:.0%}"
                    item['影響範疇'] = analysis['impact_scope']
                    item['分析摘要'] = analysis['reasoning_summary']
                except concurrent.futures.TimeoutError:
                    logger.warning(f"AI analysis timed out (120s) for: {item.get('標題', '')[:40]}")
                    item['市場'] = '未知'
                    item['信心度'] = 'N/A'
                    item['影響範疇'] = '短期'
                    item['分析摘要'] = 'AI 分析逾時 (120s)'
                except Exception as e:
                    logger.warning(f"AI analysis failed for news: {e}")
                    item['市場'] = '未知'
                    item['信心度'] = 'N/A'
                    item['影響範疇'] = '短期'
                    item['分析摘要'] = f"分析異常: {e}"
                finally:
                    ai_executor.shutdown(wait=False)

                enhanced_results.append(item)
        else:
            for item in results:
                item['市場'] = '未知'
                item['信心度'] = 'N/A'
                item['影響範疇'] = '短期'
                item['分析摘要'] = 'AI 分析未啟用'
                enhanced_results.append(item)

        _set_status(news_key, 'running', 95,
                    f'寫入 {len(enhanced_results)} 則中/英文新聞資料至同一 Excel...')
        news_mgr.write_news(ticker, enhanced_results)
        elapsed = time.time() - start_time
        _set_status(news_key, 'done', 100,
                    f'✅ {ticker} 新聞更新完成，共 {len(enhanced_results)} 則 (中/英文)，總耗時 {elapsed:.2f} 秒')
        logger.info(f"[Freshness] News refresh for {ticker} completed. {len(enhanced_results)} items. Total elapsed: {elapsed:.2f}s")

        # 成功後設定 cooldown
        _news_cooldown[ticker] = time.time()

    except Exception as e:
        logger.error(f"News refresh failed for {ticker}: {e}", exc_info=True)
        _set_status(news_key, 'error', 0, f'❌ 新聞更新錯誤: {e}')


def trigger_news_refresh(ticker: str, limit: int = 50, en_limit: int = 0) -> bool:
    """
    Trigger news refresh for Chinese and/or English news if not already running and cooldown passed.
    """
    ticker = ticker.upper()

    # 1. 使用新聞專用 status key 判斷是否正在執行
    current = get_news_refresh_status(ticker)
    if current.get('status') == 'running':
        logger.info(f"[News] {ticker} news refresh already in progress, skipping.")
        return False

    # 2. Check Cooldown (5 minutes) — 僅在 refresh_news_background 成功後才設定
    now = time.time()
    if ticker in _news_cooldown and (now - _news_cooldown[ticker]) < 300:
        logger.info(f"[Cooldown] News refresh for {ticker} skipped (too soon).")
        return False

    is_tw = ticker.isdigit() or ".TW" in ticker
    market = 'tw' if is_tw else 'us'

    logger.info(f"[News] Triggering background news refresh for {ticker} (market={market}, limit={limit}, en_limit={en_limit})")
    thread = threading.Thread(
        target=refresh_news_background,
        args=(ticker, market, limit, en_limit),
        daemon=True
    )
    thread.start()
    return True
# Global cooldown tracker for investor refresh
_investor_cooldown = {}

def refresh_tw_investor_background():
    """Background thread to refresh TWSE & TPEx investor chips, margin balances, and latest TDCC snapshot."""
    from stock_Django.stock_investor import StockInvestorManager
    from stock_Django.stock_investor_tpex import TPExInvestorManager
    from stock_Django.sync_margin_cli import sync_recent_margin_days

    label = "TW_ALL"
    _set_status(label, 'running', 10, '正在初始化台灣市場（上市＋上櫃＋融資融券）更新任務...')

    try:
        # 1. TWSE (Listed + Backfill)
        _set_status(label, 'running', 20, '1/3: 正在更新台灣上市股票三大法人資料...')
        twse_mgr = StockInvestorManager()
        twse_mgr.update_investor_data()

        # 2. TPEx (OTC)
        _set_status(label, 'running', 55, '2/3: 正在更新台灣上櫃股票三大法人與資券資料...')
        tpex_mgr = TPExInvestorManager()
        tpex_mgr.update_tpex_investor()

        # 3. TWSE & TPEx Margin Balance REST Sync
        _set_status(label, 'running', 80, '3/3: 正在同步全市場融資融券餘額資料...')
        sync_recent_margin_days(days_back=5)

        invalidate_chip_caches(None)
        _set_status(label, 'done', 100, '台灣市場法人與融資融券資料更新成功')
    except Exception as e:
        logger.error(f"TW Investor refresh failed: {e}")
        _set_status(label, 'error', 0, f'更新失敗: {e}')


def refresh_us_investor_background(tickers: list = None):
    """Background thread to refresh US institutional data and latest 13F filings."""
    from stock_Django.stock_investor_us import USStockInvestorManager

    if not tickers:
        tickers = ['AAPL', 'NVDA', 'TSLA', 'MSFT', 'AMZN', 'GOOGL', 'META', 'AMD', 'TSM', 'AVGO']

    label = "US_ALL"
    _set_status(label, 'running', 10, f'正在準備更新 {len(tickers)} 檔美股法人持股...')

    try:
        us_mgr = USStockInvestorManager()
        for i, ticker in enumerate(tickers):
            progress = 10 + int((i / len(tickers)) * 80)
            _set_status(label, 'running', progress, f'正在更新 {ticker} ({i+1}/{len(tickers)})...')
            us_mgr.update_investor_db([ticker])
            invalidate_chip_caches(ticker)

        invalidate_chip_caches(None)
        _set_status(label, 'done', 100, f'美股市場 {len(tickers)} 檔法人持股更新完成')
    except Exception as e:
        _set_status(label, 'error', 0, f'更新失敗: {e}')


def sync_market_metrics_task(engine) -> dict:
    """
    定期（每日下午 5:00）同步台股（由 twse-cli / tpex-cli）與美股（由 yfinance）的最新指標，
    並大量寫入 stock_metrics 資料表。
    """
    import os
    import subprocess
    import json
    import re
    import time
    from pathlib import Path
    import platform
    from sqlalchemy import text
    import yfinance as yf
    from curl_cffi.requests import Session as CurlSession

    logger.info("[Metrics] Starting sync_market_metrics_task...")
    summary = {"tw_synced": 0, "us_synced": 0, "errors": []}

    current_file_dir = Path(__file__).resolve().parent
    _CLI_BASE_DIR = current_file_dir.parents[1] / "twse-cli-v2" / "bin"
    _CLI_EXE = str(_CLI_BASE_DIR / ("twse-cli.exe" if platform.system() == "Windows" else "twse-cli"))
    if not Path(_CLI_EXE).exists():
        _CLI_EXE = r"e:\Infinity\mydjango\twse-cli-v2\bin\twse-cli.exe"

    _TPEX_CLI_BASE_DIR = current_file_dir.parents[1] / "tpex-cli" / "bin"
    _TPEX_CLI_EXE = str(_TPEX_CLI_BASE_DIR / ("tpex-pp-cli.exe" if platform.system() == "Windows" else "tpex-pp-cli"))
    if not Path(_TPEX_CLI_EXE).exists():
        _TPEX_CLI_EXE = r"e:\Infinity\mydjango\tpex-cli\bin\tpex-pp-cli.exe"

    def safe_float(val):
        try:
            return float(val) if val and str(val).strip() not in ["", "-", "N/A"] else None
        except:
            return None

    # --- 台股上市 ---
    if Path(_CLI_EXE).exists():
        try:
            cmd = [_CLI_EXE, "exchange-report", "list-exchangereport-3",
                   "--json", "--no-color", "--no-input", "--yes"]
            process = subprocess.run(cmd, capture_output=True, timeout=60)
            raw_text = process.stdout.decode("utf-8", errors="replace")
            cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', raw_text)
            parsed = json.loads(cleaned)
            all_stocks = parsed.get("results", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])

            tw_data = []
            for item in all_stocks:
                symbol = str(item.get("Code", item.get("證券代號", ""))).strip()
                if not symbol:
                    continue
                pe = safe_float(item.get("PEratio"))
                pb = safe_float(item.get("PBratio"))
                dy = safe_float(item.get("DividendYield"))
                tw_data.append({"market": "tw", "symbol": symbol, "pe": pe, "pb": pb, "dy": dy})

            if tw_data:
                query = text("""
                    INSERT INTO stock_metrics (market, symbol, pe, pb, dividend_yield, updated_at)
                    VALUES (:market, :symbol, :pe, :pb, :dy, NOW())
                    ON DUPLICATE KEY UPDATE
                        pe = VALUES(pe),
                        pb = VALUES(pb),
                        dividend_yield = VALUES(dividend_yield),
                        updated_at = NOW()
                """)
                with engine.connect() as conn:
                    batch_size = 100
                    for i in range(0, len(tw_data), batch_size):
                        batch = tw_data[i:i+batch_size]
                        conn.execute(query, batch)
                    conn.commit()
                summary["tw_synced"] += len(tw_data)
                logger.info(f"[Metrics] Synced {len(tw_data)} TWSE stock metrics.")
        except Exception as e:
            logger.error(f"Failed to sync TWSE metrics: {e}")
            summary["errors"].append(f"TWSE sync error: {str(e)}")
    else:
        logger.warning(f"twse-cli not found at {_CLI_EXE}")

    # --- 台股上櫃 ---
    if Path(_TPEX_CLI_EXE).exists():
        try:
            cmd = [_TPEX_CLI_EXE, "tpex-mainboard-peratio-analysis", "list",
                   "--json", "--no-color", "--no-input", "--yes"]
            process = subprocess.run(cmd, capture_output=True, timeout=60)
            raw_text = process.stdout.decode("utf-8", errors="replace")
            cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', raw_text)
            parsed = json.loads(cleaned)
            all_stocks = parsed.get("results", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])

            tw_otc_data = []
            for item in all_stocks:
                symbol = str(item.get("SecuritiesCompanyCode", "")).strip()
                if not symbol:
                    continue
                pe = safe_float(item.get("PriceEarningRatio"))
                pb = safe_float(item.get("PriceBookRatio"))
                dy = safe_float(item.get("YieldRatio"))
                tw_otc_data.append({"market": "tw", "symbol": symbol, "pe": pe, "pb": pb, "dy": dy})

            if tw_otc_data:
                query = text("""
                    INSERT INTO stock_metrics (market, symbol, pe, pb, dividend_yield, updated_at)
                    VALUES (:market, :symbol, :pe, :pb, :dy, NOW())
                    ON DUPLICATE KEY UPDATE
                        pe = VALUES(pe),
                        pb = VALUES(pb),
                        dividend_yield = VALUES(dividend_yield),
                        updated_at = NOW()
                """)
                with engine.connect() as conn:
                    batch_size = 100
                    for i in range(0, len(tw_otc_data), batch_size):
                        batch = tw_otc_data[i:i+batch_size]
                        conn.execute(query, batch)
                    conn.commit()
                summary["tw_synced"] += len(tw_otc_data)
                logger.info(f"[Metrics] Synced {len(tw_otc_data)} TPEx stock metrics.")
        except Exception as e:
            logger.error(f"Failed to sync TPEx metrics: {e}")
            summary["errors"].append(f"TPEx sync error: {str(e)}")
    else:
        logger.warning(f"tpex-cli not found at {_TPEX_CLI_EXE}")

    # --- 美股 ---
    try:
        with engine.connect() as conn:
            # 僅獲取已載入歷史價格的活躍美股，防止大批量查詢觸發 yfinance 限流
            rows = conn.execute(text("SELECT DISTINCT number FROM stock_cost_us")).fetchall()
            us_symbols = [r[0].strip().upper() for r in rows if r[0]]

        if us_symbols:
            logger.info(f"[Metrics] Syncing metrics for {len(us_symbols)} US stocks using yfinance...")
            yf_session = CurlSession(verify=False)
            us_data = []
            for ticker in us_symbols:
                try:
                    t_obj = yf.Ticker(ticker, session=yf_session)
                    info = t_obj.info
                    pe = info.get('trailingPE')
                    pb = info.get('priceToBook')
                    dy = info.get('dividendYield')
                    if dy is not None:
                        dy = float(dy) * 100
                    pe = float(pe) if pe is not None else None
                    pb = float(pb) if pb is not None else None

                    us_data.append({"market": "us", "symbol": ticker, "pe": pe, "pb": pb, "dy": dy})
                    time.sleep(0.5)
                except Exception as e_t:
                    logger.warning(f"Failed to fetch metrics for US ticker {ticker}: {e_t}")

            if us_data:
                query = text("""
                    INSERT INTO stock_metrics (market, symbol, pe, pb, dividend_yield, updated_at)
                    VALUES (:market, :symbol, :pe, :pb, :dy, NOW())
                    ON DUPLICATE KEY UPDATE
                        pe = VALUES(pe),
                        pb = VALUES(pb),
                        dividend_yield = VALUES(dividend_yield),
                        updated_at = NOW()
                """)
                with engine.connect() as conn:
                    batch_size = 100
                    for i in range(0, len(us_data), batch_size):
                        batch = us_data[i:i+batch_size]
                        conn.execute(query, batch)
                    conn.commit()
                summary["us_synced"] += len(us_data)
                logger.info(f"[Metrics] Synced {len(us_data)} US stock metrics.")
    except Exception as e:
        logger.error(f"Failed to sync US metrics: {e}")
        summary["errors"].append(f"US sync error: {str(e)}")

    return summary

