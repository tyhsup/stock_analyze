# -*- coding: utf-8 -*-
"""
LLM Wiki Celery Tasks
提供排程自動執行知識庫索引差異同步。
"""

import logging
from celery import shared_task

logger = logging.getLogger(__name__)


@shared_task(bind=True, name="llm_wiki.tasks.sync_wiki_index_task", max_retries=0)
def sync_wiki_index_task(self, dry_run=False):
    """
    原 LLM Wiki 已改寫為 AI 股票分析頁面，已停用自動知識庫向量同步任務。
    """
    logger.info("[Celery] 舊版 daily-sync-wiki-index 排程已停用，略過執行。")
    return {"status": "disabled", "message": "LLM Wiki 已改寫為 AI 股票分析頁面"}
