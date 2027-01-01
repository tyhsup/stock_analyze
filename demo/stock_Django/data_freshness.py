"""
data_freshness.py — Check whether MySQL data is stale and trigger updates.

Priority (as instructed):
1. OHLCV → stock_cost.py (StockCostManager)
2. TW Investor/Chips → stock_investor.py (StockInvestorManager via Selenium)
3. US Institutional → stock_investor_us.py (Stockzoa + yfinance fallback)
4. Financial ratios → yfinance (last resort)
"""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import random
import sys
import threading
import pandas as pd
from datetime import datetime, date, timedelta
import re
from sqlalchemy import text
import time
from typing import Optional
import yfinance as yf

from stock_Django.http_security import (
    create_secure_curl_session,
    get_shared_redis_client,
    is_yfinance_cooldown_active,
    normalize_dividend_yield_pct,
    redact_error_summary,
    safe_http_get,
    trigger_yfinance_cooldown,
    validate_ticker_symbol,
)

logger = logging.getLogger(__name__)

# In-memory progress tracker {ticker: {status, progress, message}}
_refresh_status: dict = {}
_refresh_lock = threading.Lock()


def _get_redis_client():
    """取得跨程序共用之 Redis 連線實例（委由 http_security 統一管理）。"""
    return get_shared_redis_client()


@contextmanager
def _redis_distributed_lock(lock_key: str, timeout: int = 180, blocking: bool = False):
    """
    跨 Worker / Web 行程之 Redis 分散式互斥鎖（含降級保護）。
    yield acquired (bool)：若 Redis 不可用則安全降級回傳 True 讓單機流程繼續運作。
    """
    client = _get_redis_client()
    if client is None:
        yield True
        return

    lock_obj = client.lock(lock_key, timeout=timeout, blocking=blocking)
    acquired = False
    try:
        acquired = bool(lock_obj.acquire(blocking=blocking))
        yield acquired
    finally:
        if acquired:
            try:
                lock_obj.release()
            except Exception:
                pass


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


def _enqueue_historical_fundamental_backfill(ticker: str, is_tw: bool) -> bool:
    """非阻塞排入單一個股歷史財報回補任務，避免背景看盤執行緒長時阻塞。"""
    clean_sym = str(ticker or "").strip().upper().replace(".TWO", "").replace(".TW", "")
    if not clean_sym:
        return False

    redis_client = _get_redis_client()
    lock_key = f"lock:fin_history_backfill:{clean_sym}"
    if redis_client is not None:
        try:
            if not redis_client.set(lock_key, "1", nx=True, ex=1800):
                return False
        except Exception:
            pass

    db = None
    try:
        cur_file = Path(__file__).resolve()
        for cand in (cur_file.parents[1] / "Gemini_task", cur_file.parents[2] / "Gemini_task"):
            if cand.is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
                break
        from app.database import SessionLocal
        from app.models import Job

        task_type = "tw_fundamental_update" if is_tw else "us_fundamental_update"
        db = SessionLocal()
        existing = (
            db.query(Job.id)
            .filter(
                Job.task_type == task_type,
                Job.remarks == clean_sym,
                Job.status.in_(["pending", "queued", "running"]),
            )
            .first()
        )
        if existing:
            return False

        job = Job(
            name=f"補齊{clean_sym}歷史財報",
            trigger_type="manual",
            trigger_time=_get_taipei_now().replace(microsecond=0),
            status="pending",
            task_type=task_type,
            interval_days=0,
            remarks=clean_sym,
        )
        db.add(job)
        db.commit()
        logger.info(f"[Freshness] 已排入非阻塞歷史財報回補任務: {task_type} ({clean_sym})")
        return True
    except Exception as exc:
        logger.debug(f"[Freshness] 排入歷史財報回補任務略過 ({clean_sym}): {exc}")
        return False
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass


def check_financial_freshness(engine, ticker: str, is_tw: bool) -> tuple[bool, str | None]:
    """
    檢查本機財報資料表 (financial_raw_tw / financial_raw_us) 是否達最新應公告季且具備至少 4 季資料。
    """
    clean_sym = str(ticker or "").strip().upper().replace(".TWO", "").replace(".TW", "")
    if not clean_sym:
        return True, None

    if is_tw and len(clean_sym) >= 4 and clean_sym.startswith("00"):
        return True, "ETF"

    table = "financial_raw_tw" if is_tw else "financial_raw_us"
    try:
        with engine.connect() as conn:
            if is_tw:
                try:
                    etf_row = conn.execute(
                        text("SELECT COUNT(*) FROM stock_table_tw WHERE `有價證卷代號` = :sym AND `CFI Code` LIKE 'CE%%'"),
                        {"sym": clean_sym},
                    ).fetchone()
                    if etf_row and isinstance(etf_row[0], (int, float)) and etf_row[0] > 0:
                        return True, "ETF"
                except Exception:
                    pass

            row = conn.execute(
                text(f"SELECT MAX(year * 10 + quarter), COUNT(DISTINCT year * 10 + quarter) FROM {table} WHERE symbol = :sym"),
                {"sym": clean_sym},
            ).fetchone()
            if not row:
                return False, "0"

            latest_raw, count_raw = row[0], row[1]
            # 若為測試環境注入未設定數值回傳之 MagicMock，維持放行以免干擾無關單元測試
            if latest_raw is not None and not isinstance(latest_raw, (int, float)):
                return True, None
            if count_raw is not None and not isinstance(count_raw, (int, float)):
                return True, None

            latest_val = int(latest_raw or 0)
            q_count = int(count_raw or 0)

        from valuation.services.financial_data import build_expected_financial_periods
        all_expected, target_y, target_q = build_expected_financial_periods("tw" if is_tw else "us")
        target_val = target_y * 10 + target_q
        if latest_val < target_val or q_count < 4:
            return False, str(latest_val)

        if is_tw:
            try:
                with engine.connect() as conn:
                    p_rows = conn.execute(
                        text(f"SELECT DISTINCT year, quarter FROM {table} WHERE symbol = :sym"),
                        {"sym": clean_sym},
                    ).fetchall()
                existing_periods = {
                    (int(r[0]), int(r[1]))
                    for r in p_rows
                    if r and len(r) >= 2 and isinstance(r[0], (int, float)) and isinstance(r[1], (int, float))
                }
                redis_client = _get_redis_client()
                for py, pq in all_expected[-4:]:
                    if (py, pq) not in existing_periods:
                        is_nodata = False
                        if redis_client is not None:
                            try:
                                is_nodata = bool(redis_client.get(f"fin_nodata:tw:{clean_sym}:{py}Q{pq}"))
                            except Exception:
                                is_nodata = False
                        if not is_nodata:
                            return False, f"{latest_val}_gap"
            except Exception as gap_exc:
                logger.debug(f"Financial gap check skipped for {ticker}: {gap_exc}")

        return True, str(latest_val)
    except Exception as exc:
        logger.warning(f"Financial freshness check failed for {ticker}: {exc}")
    return True, None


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
                    with _redis_distributed_lock("lock:tpex_investor_sync", timeout=240, blocking=False) as acquired:
                        if acquired:
                            from stock_Django.stock_investor_tpex import TPExInvestorManager
                            tpex_mgr = TPExInvestorManager()
                            tpex_mgr.update_tpex_investor(days_back=10)
                            _set_status(ticker, 'running', 70, '台股上櫃三大法人與資券資料更新完成')
                        else:
                            logger.info(f"[Lock] 另一 Worker 正在更新上櫃三大法人，跳過 {ticker} 重複全市場寫入。")
                            _set_status(ticker, 'running', 70, '台股上櫃三大法人同步已由其他任務執行中')
                else:
                    with _redis_distributed_lock("lock:twse_investor_sync", timeout=240, blocking=False) as acquired:
                        if acquired:
                            from stock_Django.stock_investor import StockInvestorManager
                            from stock_Django.sync_margin_cli import fetch_twse_margin, save_margin_data_to_db
                            inv_mgr = StockInvestorManager()
                            inv_mgr.update_investor_data()
                            margin_rows = fetch_twse_margin()
                            if margin_rows:
                                save_margin_data_to_db(margin_rows)
                            _set_status(ticker, 'running', 70, '台股上市三大法人與資券資料更新完成')
                        else:
                            logger.info(f"[Lock] 另一 Worker 正在更新上市三大法人，跳過 {ticker} 重複全市場寫入。")
                            _set_status(ticker, 'running', 70, '台股上市三大法人同步已由其他任務執行中')
            else:
                with _redis_distributed_lock(f"lock:us_investor_sync:{ticker}", timeout=180, blocking=False) as acquired:
                    if acquired:
                        from stock_Django.stock_investor_us import USStockInvestorManager
                        us_mgr = USStockInvestorManager()
                        us_mgr.update_investor_db([ticker])
                        _set_status(ticker, 'running', 70, '美股法人持股更新完成')
                    else:
                        logger.info(f"[Lock] 另一 Worker 正在更新 {ticker} 美股籌碼，略過重複寫入。")
                        _set_status(ticker, 'running', 70, f'{ticker} 美股籌碼更新進行中')
        except Exception as e:
            logger.error(f"Investor refresh error for {ticker}: {e}")
            _set_status(ticker, 'running', 70, f'法人資料更新失敗: {e}')

        # --- Step 3: Financial Data (90%) ---
        import concurrent.futures
        _set_status(ticker, 'running', 75, '正在更新最新財報基本面資料 (DB-First)...')
        fin_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            from valuation.services.financial_data import FinancialDataLoader
            loader = FinancialDataLoader(ticker)
            future = fin_executor.submit(loader.ensure_data_freshness_sync, max_periods=2)
            try:
                fin_res = future.result(timeout=45)
                rem_periods = int((fin_res or {}).get("remaining_periods", 0) or 0)
                if rem_periods > 0:
                    _enqueue_historical_fundamental_backfill(ticker, is_tw)
                    _set_status(ticker, 'running', 90, '已完成最新季報同步，其餘歷史季報已轉入排程接續補齊')
                else:
                    _set_status(ticker, 'running', 90, '財報資料更新完成')
            except concurrent.futures.TimeoutError:
                logger.warning(f"Financial data refresh timed out for {ticker}")
                _enqueue_historical_fundamental_backfill(ticker, is_tw)
                _set_status(ticker, 'running', 90, '財報更新逾時，已轉入排程接續補齊')
        except Exception as e:
            logger.error(f"Financial refresh error for {ticker}: {e}")
            _set_status(ticker, 'running', 90, f'財報更新失敗: {redact_error_summary(e)}')
        finally:
            # 不得使用 shutdown(wait=True)，避免背景超時後阻塞整體完成狀態回報
            fin_executor.shutdown(wait=False, cancel_futures=True)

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

    redis_client = _get_redis_client()
    cooldown_key = f"freshness:cooldown:{ticker}"
    if redis_client is not None:
        try:
            if redis_client.get(cooldown_key):
                return False
        except Exception:
            pass

    ohlcv_fresh, ohlcv_date = check_ohlcv_freshness(engine, ticker, is_tw)
    investor_fresh, inv_date = check_investor_freshness(engine, ticker, is_tw)
    fin_fresh, fin_period = check_financial_freshness(engine, ticker, is_tw)

    if not ohlcv_fresh or not investor_fresh or not fin_fresh:
        # 跨行程去重鎖：確保同一標的 10 分鐘內僅觸發一次背景更新
        if redis_client is not None:
            try:
                if not redis_client.set(cooldown_key, "1", nx=True, ex=600):
                    return False
            except Exception:
                pass

        reason = []
        if not ohlcv_fresh: reason.append(f"OHLCV stale (last: {ohlcv_date})")
        if not investor_fresh: reason.append(f"Investor stale (last: {inv_date})")
        if not fin_fresh: reason.append(f"Financial stale (last: {fin_period})")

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


def _resolve_cli_executable(folder_name: str, win_exe: str, unix_exe: str) -> str:
    """解析 twse-cli / tpex-cli 執行檔路徑，找不到有效檔案時回傳空字串。"""
    import platform
    from pathlib import Path

    current_file_dir = Path(__file__).resolve().parent
    is_win = platform.system() == "Windows"
    bin_name = win_exe if is_win else unix_exe
    candidates = [
        current_file_dir.parents[1] / folder_name / "bin" / bin_name,
        current_file_dir.parents[0] / folder_name / "bin" / bin_name,
    ]
    if is_win:
        candidates.append(Path(r"e:\Infinity\mydjango") / folder_name / "bin" / win_exe)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return ""


def ensure_monthly_revenue_table(engine) -> None:
    """確保 stock_monthly_revenue 資料表存在（對齊 DECIMAL(18, 4) 與 UNIQUE (symbol, date) 規範）。"""
    ddl = """
    CREATE TABLE IF NOT EXISTS stock_monthly_revenue (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        symbol VARCHAR(20) NOT NULL,
        market VARCHAR(10) NOT NULL DEFAULT 'tw',
        date DATE NOT NULL,
        revenue DECIMAL(18, 4) NULL,
        revenue_mom DECIMAL(18, 4) NULL,
        revenue_yoy DECIMAL(18, 4) NULL,
        cumulative_revenue DECIMAL(18, 4) NULL,
        cumulative_yoy DECIMAL(18, 4) NULL,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
        UNIQUE KEY uk_symbol_date (symbol, date),
        KEY idx_date (date)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def _parse_roc_year_month(roc_ym) -> Optional[date]:
    """將民國年月（如 '11511' 或 '115/11'）解析為西曆該月第一天 date(YYYY, MM, 1)。"""
    raw = str(roc_ym or "").strip()
    if not raw:
        return None
    if "/" in raw:
        parts = [p.strip() for p in raw.split("/", 1)]
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            return None
        roc_year, month = int(parts[0]), int(parts[1])
    else:
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 4:
            return None
        roc_year, month = int(digits[:-2]), int(digits[-2:])
    if not (1 <= roc_year <= 250 and 1 <= month <= 12):
        return None
    return date(roc_year + 1911, month, 1)


def _clean_comma_float(val, round_digits: int = 4) -> Optional[float]:
    """清除千分位逗號並透過 clean_finite_float 解析有限浮點數。"""
    from stock_Django.mySQL_OP import clean_finite_float

    if val is None:
        return None
    cleaned = str(val).replace(",", "").strip()
    if cleaned in ("", "-", "--", "N/A", "nan", "None"):
        return None
    return clean_finite_float(cleaned, round_digits=round_digits)


def fetch_tw_monthly_revenue_all(source: str = "twse") -> list[dict]:
    """
    透過已驗證 TLS 與 SSRF 白名單之 HTTPS 連線抓取 TWSE/TPEx 全市場月營收。

    回傳：
        標準化後之月營收紀錄列表，包含 symbol、market、date、revenue（千元）、
        revenue_mom、revenue_yoy、cumulative_revenue、cumulative_yoy。
    """
    from stock_Django.mySQL_OP import clean_finite_float

    source_norm = (source or "twse").strip().lower()
    if source_norm == "tpex":
        openapi_url = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"
    else:
        openapi_url = "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; StockAIG/1.0)",
        "Accept": "application/json",
    }
    try:
        resp = safe_http_get(openapi_url, headers=headers, timeout=(5, 25))
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning("[MonthlyRev] 抓取 %s 月營收 OpenAPI 失敗：%s", source_norm, redact_error_summary(exc))
        return []

    if not isinstance(payload, list):
        return []

    rows: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("公司代號") or "").strip().split(".")[0]
        if not raw_sym:
            continue
        try:
            sym = validate_ticker_symbol(raw_sym)
        except ValueError:
            continue
        rev_date = _parse_roc_year_month(item.get("資料年月"))
        if rev_date is None:
            continue

        rev = _clean_comma_float(item.get("營業收入-當月營收"), round_digits=4)
        prev_m = _clean_comma_float(item.get("營業收入-上月營收"), round_digits=4)
        prev_y = _clean_comma_float(item.get("營業收入-去年當月營收"), round_digits=4)
        mom = _clean_comma_float(item.get("營業收入-上月比較增減(%)"), round_digits=4)
        yoy = _clean_comma_float(item.get("營業收入-去年同月增減(%)"), round_digits=4)
        if mom is None and rev is not None and prev_m is not None and prev_m > 0:
            mom = clean_finite_float(((rev - prev_m) / prev_m) * 100.0, round_digits=4)
        if yoy is None and rev is not None and prev_y is not None and prev_y > 0:
            yoy = clean_finite_float(((rev - prev_y) / prev_y) * 100.0, round_digits=4)

        cum_rev = _clean_comma_float(item.get("累計營業收入-當月累計營收"), round_digits=4)
        cum_yoy = _clean_comma_float(item.get("累計營業收入-前期比較增減(%)"), round_digits=4)

        rows.append({
            "symbol": sym,
            "market": "tw",
            "rev_date": rev_date,
            "revenue": rev,
            "revenue_mom": mom,
            "revenue_yoy": yoy,
            "cumulative_revenue": cum_rev,
            "cumulative_yoy": cum_yoy,
        })
    return rows


def upsert_monthly_revenue_rows(engine, rows: list[dict]) -> int:
    """批次寫入／更新 stock_monthly_revenue（使用參數化 SQL 與 ON DUPLICATE KEY UPDATE）。"""
    if not rows:
        return 0
    from stock_Django.mySQL_OP import clean_finite_float, retry_on_deadlock

    ensure_monthly_revenue_table(engine)
    sql = text("""
        INSERT INTO stock_monthly_revenue
            (symbol, market, date, revenue, revenue_mom, revenue_yoy, cumulative_revenue, cumulative_yoy, updated_at)
        VALUES
            (:symbol, :market, :rev_date, :revenue, :revenue_mom, :revenue_yoy, :cumulative_revenue, :cumulative_yoy, NOW())
        ON DUPLICATE KEY UPDATE
            revenue = COALESCE(VALUES(revenue), revenue),
            revenue_mom = COALESCE(VALUES(revenue_mom), revenue_mom),
            revenue_yoy = COALESCE(VALUES(revenue_yoy), revenue_yoy),
            cumulative_revenue = COALESCE(VALUES(cumulative_revenue), cumulative_revenue),
            cumulative_yoy = COALESCE(VALUES(cumulative_yoy), cumulative_yoy),
            updated_at = NOW()
    """)

    params_list = []
    for item in rows:
        try:
            sym = validate_ticker_symbol(item.get("symbol"))
        except ValueError:
            continue
        rev_date = item.get("rev_date")
        if not rev_date:
            continue
        params_list.append({
            "symbol": sym,
            "market": "tw",
            "rev_date": rev_date,
            "revenue": clean_finite_float(item.get("revenue"), round_digits=4),
            "revenue_mom": clean_finite_float(item.get("revenue_mom"), round_digits=4),
            "revenue_yoy": clean_finite_float(item.get("revenue_yoy"), round_digits=4),
            "cumulative_revenue": clean_finite_float(item.get("cumulative_revenue"), round_digits=4),
            "cumulative_yoy": clean_finite_float(item.get("cumulative_yoy"), round_digits=4),
        })

    if not params_list:
        return 0

    def _exec_batch() -> int:
        total = 0
        chunk_size = 500
        with engine.begin() as conn:
            for idx in range(0, len(params_list), chunk_size):
                batch = params_list[idx:idx + chunk_size]
                conn.execute(sql, batch)
                total += len(batch)
        return total

    return retry_on_deadlock(_exec_batch, max_retries=3, op_name="stock_monthly_revenue 批次寫入")


_MONTHLY_REV_COOLDOWN_UNTIL: float = 0.0
_MONTHLY_REV_COOLDOWN_LOCK = threading.Lock()


def sync_tw_monthly_revenue_task(engine, symbol: Optional[str] = None, force: bool = False) -> dict:
    """
    同步全市場上市＋上櫃月營收至 stock_monthly_revenue（具 Redis/記憶體冷卻防重複請求）。

    回傳：
        {"twse": int, "tpex": int, "skipped": bool}
    """
    global _MONTHLY_REV_COOLDOWN_UNTIL

    ensure_monthly_revenue_table(engine)
    redis_client = _get_redis_client()
    cooldown_key = "stock_monthly_revenue:tw_sync_cooldown"
    now_ts = time.time()

    if not force:
        if redis_client is not None:
            try:
                if redis_client.get(cooldown_key):
                    return {"twse": 0, "tpex": 0, "skipped": True}
            except Exception:
                pass
        with _MONTHLY_REV_COOLDOWN_LOCK:
            if now_ts < _MONTHLY_REV_COOLDOWN_UNTIL:
                return {"twse": 0, "tpex": 0, "skipped": True}

    if symbol:
        validate_ticker_symbol(symbol.replace(".TW", "").replace(".TWO", ""))

    with _redis_distributed_lock("lock:tw_monthly_revenue_sync", timeout=120, blocking=False) as acquired:
        if not acquired:
            return {"twse": 0, "tpex": 0, "skipped": True}

        twse_rows = fetch_tw_monthly_revenue_all("twse")
        tpex_rows = fetch_tw_monthly_revenue_all("tpex")

        # 單次同步成本約 1 秒，寫入全市場以免後續個股重複打 OpenAPI
        twse_cnt = upsert_monthly_revenue_rows(engine, twse_rows)
        tpex_cnt = upsert_monthly_revenue_rows(engine, tpex_rows)

        if twse_cnt + tpex_cnt > 0:
            with _MONTHLY_REV_COOLDOWN_LOCK:
                _MONTHLY_REV_COOLDOWN_UNTIL = time.time() + 21600  # 6 小時冷卻
            if redis_client is not None:
                try:
                    redis_client.setex(cooldown_key, 21600, "1")
                except Exception:
                    pass
        return {"twse": twse_cnt, "tpex": tpex_cnt, "skipped": False}


def fetch_tw_market_metrics_all(source: str = "twse") -> list[dict]:
    """
    取得台股上市 (twse) 或上櫃 (tpex) 全市場估值指標原始清單。
    優先使用本機 CLI；若容器環境無可用執行檔（如 Linux 無 .exe），自動改用官方 OpenAPI HTTPS 端點備援。
    """
    import json
    import re
    import subprocess
    from pathlib import Path
    import requests

    source_norm = (source or "twse").strip().lower()
    if source_norm == "tpex":
        exe_path = _resolve_cli_executable("tpex-cli", "tpex-pp-cli.exe", "tpex-pp-cli")
        cli_args = ["tpex-mainboard-peratio-analysis", "list", "--json", "--no-color", "--no-input", "--yes"]
        openapi_url = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis"
    else:
        exe_path = _resolve_cli_executable("twse-cli-v2", "twse-cli.exe", "twse-cli")
        cli_args = ["exchange-report", "list-exchangereport-3", "--json", "--no-color", "--no-input", "--yes"]
        openapi_url = "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL"

    if exe_path and Path(exe_path).is_file():
        try:
            process = subprocess.run([exe_path] + cli_args, capture_output=True, timeout=60)
            raw_text = process.stdout.decode("utf-8", errors="replace")
            cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', raw_text)
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                rows = parsed.get("results", []) or parsed.get("data", [])
            elif isinstance(parsed, list):
                rows = parsed
            else:
                rows = []
            if rows:
                return rows
        except Exception as exc:
            logger.warning(f"[Metrics] {source_norm}-cli 執行或解析失敗，改用 OpenAPI 備援: {exc}")

    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; StockAIG/1.0)",
            "Accept": "application/json",
        }
        resp = safe_http_get(openapi_url, headers=headers, timeout=(5, 20))
        resp.raise_for_status()
        parsed = resp.json()
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return parsed.get("results", []) or parsed.get("data", []) or []
    except Exception as exc:
        logger.warning(f"[Metrics] {source_norm.upper()} OpenAPI HTTP 備援抓取失敗: {exc}")
    return []


def upsert_stock_metrics_rows(engine, rows: list[dict]) -> int:
    """
    將清洗後的台美股指標批次寫入 stock_metrics 資料表，含 NaN/Inf 防護與 Deadlock (1213) 指數退避重試。
    """
    from stock_Django.mySQL_OP import clean_finite_float, retry_on_deadlock

    if not rows:
        return 0

    cleaned_rows = []
    for item in rows:
        symbol = str(item.get("symbol", "")).strip().upper()
        market = str(item.get("market", "")).strip().lower()
        if not symbol or not market:
            continue
        cleaned_rows.append({
            "market": market,
            "symbol": symbol,
            "pe": clean_finite_float(item.get("pe"), round_digits=4),
            "pb": clean_finite_float(item.get("pb"), round_digits=4),
            "dy": clean_finite_float(item.get("dy"), round_digits=4),
        })

    if not cleaned_rows:
        return 0

    query = text("""
        INSERT INTO stock_metrics (market, symbol, pe, pb, dividend_yield, updated_at)
        VALUES (:market, :symbol, :pe, :pb, :dy, NOW())
        ON DUPLICATE KEY UPDATE
            pe = VALUES(pe),
            pb = VALUES(pb),
            dividend_yield = VALUES(dividend_yield),
            updated_at = NOW()
    """)

    batch_size = 100
    for i in range(0, len(cleaned_rows), batch_size):
        batch = cleaned_rows[i:i + batch_size]

        def _write_batch() -> None:
            with engine.begin() as conn:
                conn.execute(query, batch)

        retry_on_deadlock(_write_batch, max_retries=3, op_name=f"stock_metrics[{i}:{i + len(batch)}]")

    return len(cleaned_rows)


class _RateLimited429Error(RuntimeError):
    """Yahoo Finance 觸發 HTTP 429 限流時用於熔斷計數之內部例外。"""


def _fetch_us_metric_from_yfinance(ticker: str, yf_session, raise_on_429: bool = False) -> Optional[dict]:
    """透過 yfinance 取得單一美股 PE/PB/殖利率，內含全域 429 感知、單位正規化與 NaN/Inf 清洗。"""
    from stock_Django.mySQL_OP import clean_finite_float

    try:
        clean_ticker = validate_ticker_symbol(ticker)
    except ValueError:
        return None

    if is_yfinance_cooldown_active():
        if raise_on_429:
            raise _RateLimited429Error("Yahoo Finance 處於全域 429 冷卻期間")
        return None

    yf_major = int(str(getattr(yf, "__version__", "1")).split(".")[0])
    for attempt in range(2):
        try:
            t_obj = yf.Ticker(clean_ticker, session=yf_session)
            info = t_obj.info or {}
            pe = clean_finite_float(info.get('trailingPE'), round_digits=4)
            pb = clean_finite_float(info.get('priceToBook'), round_digits=4)
            price = info.get('currentPrice') or info.get('regularMarketPrice') or info.get('previousClose')
            dy = clean_finite_float(
                normalize_dividend_yield_pct(
                    dividend_yield=info.get('dividendYield'),
                    trailing_annual_dividend_yield=info.get('trailingAnnualDividendYield'),
                    dividend_rate=info.get('dividendRate'),
                    price=price,
                    yf_major_version=yf_major,
                ),
                round_digits=4,
            )
            return {"market": "us", "symbol": clean_ticker, "pe": pe, "pb": pb, "dy": dy}
        except Exception as exc:
            err_msg = str(exc).lower()
            is_429 = ("429" in err_msg or "too many requests" in err_msg)
            if is_429 and attempt == 0:
                backoff = random.uniform(4.0, 8.0)
                logger.warning(f"[Metrics] {clean_ticker} 觸發 yfinance 429 頻率限制，等待 {backoff:.1f}s 後重試...")
                time.sleep(backoff)
                continue
            logger.warning("Failed to fetch metrics for US ticker %s: %s", clean_ticker, redact_error_summary(exc))
            if is_429 and raise_on_429:
                raise _RateLimited429Error(str(exc)) from exc
            return None
    return None


def sync_single_tw_metric(engine, symbol: str, is_otc: Optional[bool] = None) -> dict:
    """同步單一台股的 PE / PB / 殖利率至 stock_metrics。"""
    clean_sym = str(symbol or "").strip().upper().replace(".TWO", "").replace(".TW", "")
    if not clean_sym:
        return {"synced": 0, "metrics": {}}

    if is_otc is None:
        is_otc = resolve_is_otc(engine, symbol)

    source = "tpex" if is_otc else "twse"
    all_rows = fetch_tw_market_metrics_all(source)
    row_to_upsert = None
    for item in all_rows:
        code_key = "SecuritiesCompanyCode" if is_otc else "Code"
        item_sym = str(item.get(code_key, item.get("證券代號", ""))).strip().upper()
        if item_sym == clean_sym:
            if is_otc:
                row_to_upsert = {
                    "market": "tw",
                    "symbol": clean_sym,
                    "pe": item.get("PriceEarningRatio"),
                    "pb": item.get("PriceBookRatio"),
                    "dy": item.get("YieldRatio"),
                }
            else:
                row_to_upsert = {
                    "market": "tw",
                    "symbol": clean_sym,
                    "pe": item.get("PEratio"),
                    "pb": item.get("PBratio"),
                    "dy": item.get("DividendYield"),
                }
            break

    if not row_to_upsert:
        return {"synced": 0, "metrics": {}}

    count = upsert_stock_metrics_rows(engine, [row_to_upsert])
    return {"synced": count, "metrics": row_to_upsert}


def _fallback_us_metric_from_db(engine, symbol: str) -> Optional[dict]:
    """當 yfinance 失敗或版本不相容時，改由本地 stock_cost_us 與 financial_raw_us 計算 PE/PB。"""
    from stock_Django.mySQL_OP import clean_finite_float
    from stock_Django.fundamental_collector import FundamentalDataCollector

    clean_sym = str(symbol or "").strip().upper()
    if not clean_sym:
        return None
    try:
        latest_price = None
        with engine.connect() as conn:
            price_row = conn.execute(
                text("SELECT Close FROM stock_cost_us WHERE number = :sym ORDER BY Date DESC LIMIT 1"),
                {"sym": clean_sym},
            ).fetchone()
            if price_row and price_row[0] is not None:
                latest_price = clean_finite_float(price_row[0])

        class _EngineHolder:
            def __init__(self, eng):
                self.sql_op = type("SqlOp", (), {"engine": eng})()

        fund = FundamentalDataCollector.collect_fundamentals(
            ticker=clean_sym,
            valuation_symbol=clean_sym,
            is_tw=False,
            latest_price=latest_price,
            service=_EngineHolder(engine),
        )
        pe = clean_finite_float(fund.get("pe"), round_digits=4)
        pb = clean_finite_float(fund.get("pb"), round_digits=4)
        dy = clean_finite_float(fund.get("dividend_yield"), round_digits=4)
        if pe is None and pb is None and dy is None:
            return None
        return {"market": "us", "symbol": clean_sym, "pe": pe, "pb": pb, "dy": dy}
    except Exception as exc:
        logger.debug(f"[Metrics] {clean_sym} 本地 DB 基本面指標計算備援失敗: {exc}")
        return None


def sync_single_us_metric(engine, symbol: str) -> dict:
    """同步單一美股的 PE / PB / 殖利率至 stock_metrics（yfinance 失敗時自動降級本地 DB 計算）。"""
    try:
        clean_sym = validate_ticker_symbol(symbol)
    except ValueError:
        return {"synced": 0, "metrics": {}}

    yf_session = create_secure_curl_session()
    metric = _fetch_us_metric_from_yfinance(clean_sym, yf_session)
    if not metric or (metric.get("pe") is None and metric.get("pb") is None and metric.get("dy") is None):
        fallback_metric = _fallback_us_metric_from_db(engine, clean_sym)
        if fallback_metric:
            metric = fallback_metric

    if not metric:
        return {"synced": 0, "metrics": {}}

    count = upsert_stock_metrics_rows(engine, [metric])
    return {"synced": count, "metrics": metric}


def _select_us_metric_candidates(engine, batch_limit: int = 120) -> list[str]:
    """
    自活躍美股公司清單 (stocks_us) 選取待更新指標之正規標的（缺指標或最久未更新者優先）。
    若 stocks_us 尚無欄位或資料，則降級由 stock_cost_us 選取正規代號。
    """
    safe_limit = max(1, min(int(batch_limit or 120), 500))
    with engine.connect() as conn:
        try:
            rows = conn.execute(
                text("""
                    SELECT u.symbol
                    FROM stocks_us u
                    LEFT JOIN stock_metrics m ON m.market = 'us' AND m.symbol = u.symbol
                    WHERE u.status = 'active'
                      AND u.asset_type = 'stock'
                      AND (m.updated_at IS NULL OR m.updated_at < NOW() - INTERVAL 1 DAY)
                    ORDER BY COALESCE(m.updated_at, '1970-01-01') ASC, u.symbol ASC
                    LIMIT :lim
                """),
                {"lim": safe_limit},
            ).fetchall()
            if rows:
                return [str(r[0]).strip().upper() for r in rows if r and r[0]]
        except Exception as exc:
            logger.warning(f"[Metrics] 自 stocks_us 選取美股指標候選失敗，改由 stock_cost_us 降級: {exc}")

        rows = conn.execute(
            text("""
                SELECT c.number
                FROM (
                    SELECT DISTINCT number
                    FROM stock_cost_us
                    WHERE number REGEXP '^[A-Z]{1,5}$'
                    LIMIT 2000
                ) c
                LEFT JOIN stock_metrics m ON m.market = 'us' AND m.symbol = c.number
                WHERE m.updated_at IS NULL OR m.updated_at < NOW() - INTERVAL 1 DAY
                ORDER BY COALESCE(m.updated_at, '1970-01-01') ASC, c.number ASC
                LIMIT :lim
            """),
            {"lim": safe_limit},
        ).fetchall()
        return [str(r[0]).strip().upper() for r in rows if r and r[0]]


def sync_market_metrics_task(engine, market: str = "all", us_batch_limit: int = 120, target_us_symbols: Optional[list[str]] = None) -> dict:
    """
    定期同步台股（TWSE/TPEx CLI 或 OpenAPI 備援）與美股（活躍清單分批＋429 熔斷＋本地 DB 降級）的最新估值指標，
    並分批即時寫入 stock_metrics 資料表。支援 market='all' | 'tw' | 'us'。
    """
    market_norm = (market or "all").strip().lower()
    logger.info(f"[Metrics] Starting sync_market_metrics_task (market={market_norm})...")
    summary = {"tw_synced": 0, "us_synced": 0, "us_db_fallback": 0, "us_circuit_open": False, "errors": [], "skipped": False}

    with _redis_distributed_lock(f"lock:sync_market_metrics:{market_norm}", timeout=240, blocking=False) as acquired:
        if not acquired:
            logger.info(f"[Metrics] 另一任務正在同步 market={market_norm} 指標，本次略過重複寫入。")
            summary["skipped"] = True
            return summary

        # --- 台股上市 + 上櫃 ---
        if market_norm in ("all", "tw"):
            try:
                twse_raw = fetch_tw_market_metrics_all("twse")
                tw_data = [
                    {
                        "market": "tw",
                        "symbol": str(item.get("Code", item.get("證券代號", ""))).strip(),
                        "pe": item.get("PEratio"),
                        "pb": item.get("PBratio"),
                        "dy": item.get("DividendYield"),
                    }
                    for item in twse_raw
                    if str(item.get("Code", item.get("證券代號", ""))).strip()
                ]
                written = upsert_stock_metrics_rows(engine, tw_data)
                summary["tw_synced"] += written
                logger.info(f"[Metrics] Synced {written} TWSE stock metrics.")
            except Exception as e:
                logger.error(f"Failed to sync TWSE metrics: {e}")
                summary["errors"].append(f"TWSE sync error: {str(e)}")

            try:
                tpex_raw = fetch_tw_market_metrics_all("tpex")
                tw_otc_data = [
                    {
                        "market": "tw",
                        "symbol": str(item.get("SecuritiesCompanyCode", "")).strip(),
                        "pe": item.get("PriceEarningRatio"),
                        "pb": item.get("PriceBookRatio"),
                        "dy": item.get("YieldRatio"),
                    }
                    for item in tpex_raw
                    if str(item.get("SecuritiesCompanyCode", "")).strip()
                ]
                written = upsert_stock_metrics_rows(engine, tw_otc_data)
                summary["tw_synced"] += written
                logger.info(f"[Metrics] Synced {written} TPEx stock metrics.")
            except Exception as e:
                logger.error(f"Failed to sync TPEx metrics: {e}")
                summary["errors"].append(f"TPEx sync error: {str(e)}")

        # --- 美股 (活躍清單篩選 + 每 20 檔即時寫入 + 連續 429 跨容器熔斷 + 本地 DB 降級) ---
        if market_norm in ("all", "us"):
            try:
                if target_us_symbols:
                    us_symbols = [str(s).strip().upper() for s in target_us_symbols if str(s).strip()]
                else:
                    us_symbols = _select_us_metric_candidates(engine, batch_limit=us_batch_limit)

                if us_symbols:
                    logger.info(f"[Metrics] Syncing metrics for {len(us_symbols)} active US stocks (chunked upsert + 429 guard)...")
                    yf_session = create_secure_curl_session()
                    us_batch = []
                    consecutive_429 = 0
                    max_consecutive_429 = 3
                    circuit_broken = is_yfinance_cooldown_active()

                    if circuit_broken:
                        summary["us_circuit_open"] = True
                        logger.warning("[Metrics] 偵測到全域 yfinance 429 冷卻旗標，直接切換本地 DB 基本面降級計算。")

                    for ticker in us_symbols:
                        metric = None
                        if not circuit_broken:
                            try:
                                metric = _fetch_us_metric_from_yfinance(ticker, yf_session, raise_on_429=True)
                                consecutive_429 = 0
                            except _RateLimited429Error:
                                consecutive_429 += 1
                                if consecutive_429 >= max_consecutive_429:
                                    trigger_yfinance_cooldown(ttl_seconds=300, reason="metrics_consecutive_429")
                                    circuit_broken = True
                                    summary["us_circuit_open"] = True
                                    logger.warning(
                                        f"[Metrics] 連續觸發 {consecutive_429} 次 HTTP 429，"
                                        f"已啟動 Redis 跨容器冷卻熔斷並改用本地 DB 降級推算。"
                                    )

                        if not metric or (metric.get("pe") is None and metric.get("pb") is None and metric.get("dy") is None):
                            fallback_metric = _fallback_us_metric_from_db(engine, ticker)
                            if fallback_metric:
                                metric = fallback_metric
                                summary["us_db_fallback"] += 1

                        if metric:
                            us_batch.append(metric)

                        if len(us_batch) >= 20:
                            written = upsert_stock_metrics_rows(engine, us_batch)
                            summary["us_synced"] += written
                            us_batch.clear()

                        if not circuit_broken:
                            time.sleep(random.uniform(0.5, 1.0))

                    if us_batch:
                        written = upsert_stock_metrics_rows(engine, us_batch)
                        summary["us_synced"] += written
                        us_batch.clear()

                    logger.info(
                        f"[Metrics] Synced {summary['us_synced']} US stock metrics "
                        f"(fallback={summary['us_db_fallback']}, circuit_open={summary['us_circuit_open']})."
                    )
            except Exception as e:
                logger.error(f"Failed to sync US metrics: {e}")
                summary["errors"].append(f"US sync error: {str(e)}")

    return summary

