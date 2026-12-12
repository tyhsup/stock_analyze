from django.apps import AppConfig
import os
import sys


class StockDjangoConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'stock_Django'

    def ready(self):
        # 僅在主進程中啟動背景排程器（防止 runserver reload 模式重複啟動）
        if os.environ.get('RUN_MAIN') == 'true':
            from django.conf import settings
            default_gt = settings.BASE_DIR.parent / "Gemini_task"
            gt_path = getattr(settings, "GEMINI_TASK_DIR", default_gt)
            GEMINI_TASK_DIR = str(gt_path)
            if os.path.isdir(GEMINI_TASK_DIR) and GEMINI_TASK_DIR not in sys.path:
                sys.path.insert(0, GEMINI_TASK_DIR)

            try:
                from app.scheduler import start_scheduler
                import logging
                logger = logging.getLogger("scheduler.main")
                logger.info("[Django Ready] 正在啟動排程器背景執行緒...")
                start_scheduler(num_workers=2)
            except Exception as exc:
                import logging
                logging.getLogger("scheduler.main").warning(f"[Django Ready] 啟動 Gemini_task 排程器略過: {exc}")
