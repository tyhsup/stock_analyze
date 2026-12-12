# -*- coding: utf-8 -*-
"""
籌碼面自動化排程任務模組 (Institutional Chips Celery Tasks)
整合台股上市櫃三大法人、融資融券、每週集保股權分散表與美股 10 大機構 SEC 13F 排程同步。
"""

import logging
import random
import time
from typing import Any, Dict

from celery import shared_task
from django.core.cache import cache

logger = logging.getLogger(__name__)


@shared_task(bind=True, name="institutional_chips.tasks.sync_tw_chips_daily_task", max_retries=1)
def sync_tw_chips_daily_task(self) -> Dict[str, Any]:
    """
    每日盤後同步台灣上市與上櫃三大法人買賣超及全市場融資融券餘額。
    內建 Redis 分散式鎖避免與手動按鈕或排程器重複併發執行。
    """
    lock_key = "celery_lock:sync_tw_chips_daily"
    if not cache.add(lock_key, "1", timeout=1800):
        logger.info("[Celery] 台股每日籌碼同步任務已在執行中，略過重複觸發。")
        return {"status": "skipped", "reason": "lock_active"}

    try:
        from stock_Django.data_freshness import invalidate_chip_caches
        from stock_Django.stock_investor import StockInvestorManager
        from stock_Django.stock_investor_tpex import TPExInvestorManager
        from stock_Django.sync_margin_cli import sync_recent_margin_days

        StockInvestorManager().update_investor_data()
        TPExInvestorManager().update_tpex_investor(days_back=5)
        margin_res = sync_recent_margin_days(days_back=5)
        invalidate_chip_caches(None)
        logger.info(f"[Celery] 台股三大法人與融資融券同步完成: {margin_res}")
        return {"status": "success", "margin": margin_res}
    except Exception as exc:
        logger.error(f"[Celery] 台股每日籌碼同步失敗: {exc}", exc_info=True)
        return {"status": "error", "message": str(exc)}
    finally:
        cache.delete(lock_key)


@shared_task(bind=True, name="institutional_chips.tasks.sync_tdcc_weekly_task", max_retries=1)
def sync_tdcc_weekly_task(self) -> Dict[str, Any]:
    """每週同步集保所全市場股權分散表 (TDCC Open Data CSV)。"""
    lock_key = "celery_lock:sync_tdcc_weekly"
    if not cache.add(lock_key, "1", timeout=1800):
        return {"status": "skipped", "reason": "lock_active"}

    try:
        from stock_Django.data_freshness import invalidate_chip_caches
        from stock_Django.stock_distribution_downloader import TDCCDistributionManager

        ok = TDCCDistributionManager().run()
        invalidate_chip_caches(None)
        return {"status": "success" if ok else "empty"}
    except Exception as exc:
        logger.error(f"[Celery] 集保週報同步失敗: {exc}", exc_info=True)
        return {"status": "error", "message": str(exc)}
    finally:
        cache.delete(lock_key)


@shared_task(bind=True, name="institutional_chips.tasks.sync_sec_13f_scheduled_task", max_retries=1)
def sync_sec_13f_scheduled_task(self) -> Dict[str, Any]:
    """
    定期同步美股 10 大知名投資機構 SEC 13F 最新季度持倉，並更新活躍美股機構持股。
    """
    lock_key = "celery_lock:sync_sec_13f_scheduled"
    if not cache.add(lock_key, "1", timeout=3600):
        return {"status": "skipped", "reason": "lock_active"}

    synced_institutions = 0
    errors = []
    try:
        from sec_edgar.services.edgar_institution_service import EdgarInstitutionService
        from stock_Django.data_freshness import invalidate_chip_caches
        from stock_Django.stock_investor_us import USStockInvestorManager

        inst_svc = EdgarInstitutionService()
        for cik in inst_svc.KNOWN_INSTITUTIONS.keys():
            try:
                res = inst_svc.sync_institution_13f(cik, quarters_limit=1)
                if res.get("status") == "success":
                    synced_institutions += 1
            except Exception as cik_err:
                errors.append(f"{cik}: {cik_err}")
                logger.warning(f"[Celery] SEC 13F 同步機構 {cik} 失敗: {cik_err}")
            time.sleep(random.uniform(2.5, 4.5))

        us_mgr = USStockInvestorManager()
        default_us = [
            "AAPL", "NVDA", "TSLA", "MSFT", "AMZN",
            "GOOGL", "META", "AMD", "TSM", "AVGO",
        ]
        us_mgr.update_investor_db(default_us)
        invalidate_chip_caches(None)
        return {
            "status": "success",
            "synced_institutions": synced_institutions,
            "errors": errors[:5],
        }
    except Exception as exc:
        logger.error(f"[Celery] SEC 13F 定時同步失敗: {exc}", exc_info=True)
        return {"status": "error", "message": str(exc)}
    finally:
        cache.delete(lock_key)
