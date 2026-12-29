import time
import queue
import logging
import threading
from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session
from .database import SessionLocal, engine
from .models import Base, Job
from .executors import EXECUTORS


def _now_taipei() -> datetime:
    """統一回傳台灣標準時間 (Asia/Taipei, UTC+8) 無時區標記 datetime，解決容器 UTC 時區偏差。"""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Taipei")).replace(tzinfo=None)
    except Exception:
        return datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)

# 初始化資料表 (SQLite)
Base.metadata.create_all(bind=engine)

logger = logging.getLogger("scheduler.core")

# 互斥任務類型分組定義（同組任務同一時間僅允許一個處於 running 狀態）
MUTEX_GROUPS = [
    {
        "tw_stock_cost",
        "tw_stock_price_only",
        "us_stock_cost",
        "us_stock_price_only",
    },
    {
        "daily_news_update",
        "tw_news_daily",
        "us_news_daily",
    },
    {
        "fundamental_update",
        "tw_fundamental_update",
        "us_fundamental_update",
    },
    {
        "tw_listed_list_update",
        "tw_otc_list_update",
    },
]

# 下游任務對上游公司清單更新任務之前置依賴關係（確保先更新名單再執行下游取得）
LIST_DEPENDENCY_MAP = {
    "tw_stock_cost": {"tw_listed_list_update", "tw_otc_list_update"},
    "tw_stock_price_only": {"tw_listed_list_update", "tw_otc_list_update"},
    "tw_fundamental_update": {"tw_listed_list_update", "tw_otc_list_update"},
    "us_stock_cost": {"us_stock_list_update"},
    "us_stock_price_only": {"us_stock_list_update"},
    "us_fundamental_update": {"us_stock_list_update"},
    "us_investor": {"us_stock_list_update"},
    "fundamental_update": {"tw_listed_list_update", "tw_otc_list_update", "us_stock_list_update"},
}

RUNNING_HEARTBEAT_TIMEOUT_MINUTES = 10
_configured_num_workers = 2


def _recover_stale_running_jobs():
    """
    啟動時恢復機制：將所有殘留 status IN ('running', 'queued') 的任務重設為 failed，
    並對具週期設定之定期任務補呼叫 reschedule_job，防止重啟後排程鏈中斷。
    """
    db = get_db_session()
    try:
        stale_jobs = db.query(Job).filter(Job.status.in_(["running", "queued"])).all()
        for job in stale_jobs:
            job.status = "failed"
            job.completion_time = _now_taipei()
            job.remarks = f"系統重啟，自動將未完成的任務標記為 failed | {job.remarks or ''}"[:500]
            logger.info(f"已恢復卡死任務 ID {job.id} ({job.name}) 為 failed")
        db.commit()
        for job in stale_jobs:
            try:
                reschedule_job(db, job)
            except Exception as re_err:
                logger.error(f"重啟復原續排任務 ID {job.id} 失敗: {re_err}")
                db.rollback()
    except Exception as e:
        logger.error(f"恢復卡死任務失敗: {e}")
        db.rollback()
    finally:
        db.close()

def _heartbeat_worker(job_id: int, stop_heartbeat_event: threading.Event):
    """
    心跳背景執行緒：每 60 秒更新一次資料庫中的 last_heartbeat
    """
    logger.info(f"Job-{job_id} 心跳執行緒已啟動")
    while not stop_heartbeat_event.wait(timeout=60):
        db = get_db_session()
        try:
            job = db.query(Job).filter(Job.id == job_id).first()
            if job and job.status == "running":
                job.last_heartbeat = _now_taipei()
                db.commit()
                logger.debug(f"Job-{job_id} 心跳已更新")
            else:
                break
        except Exception as e:
            logger.warning(f"更新 Job-{job_id} 心跳失敗: {e}")
            db.rollback()
        finally:
            db.close()
    logger.info(f"Job-{job_id} 心跳執行緒已退出")

# 全域執行佇列
job_queue = queue.Queue()

# 執行緒控制 Event
stop_event = threading.Event()

# 執行緒參考
watcher_thread = None
worker_threads = []

def get_db_session() -> Session:
    """提供獨立的 Session 供背景執行緒使用"""
    return SessionLocal()

def worker_loop(worker_id: int):
    """
    Worker 執行緒主迴圈：從 Queue 中取出 Job ID，真正開始執行前才標記為 running 與起算心跳。
    """
    logger.info(f"Worker-{worker_id} 啟動完成")
    while not stop_event.is_set():
        try:
            # 採用非阻塞或短超時，讓執行緒能定期檢查 stop_event
            job_id = job_queue.get(timeout=2)
        except queue.Empty:
            continue
            
        logger.info(f"Worker-{worker_id} 開始處理 Job ID: {job_id}")
        db = get_db_session()
        try:
            job = db.query(Job).filter(Job.id == job_id).first()
            if not job:
                logger.warning(f"Job ID {job_id} 不存在於資料庫中")
                continue
                
            if job.status not in ("queued", "running"):
                logger.warning(f"Job ID {job_id} 狀態非 queued/running (目前為 {job.status})，跳過執行")
                continue
            
            start_time = _now_taipei()
            
            # 尋找對應的執行器並執行
            executor_func = EXECUTORS.get(job.task_type)
            if not executor_func:
                raise ValueError(f"找不到任務類型 {job.task_type} 對應的執行器")
                
            # 正式進入執行：轉為 running 並初始化心跳時間（防止排隊期間遭逾時誤殺）
            job.status = "running"
            job.last_heartbeat = start_time
            db.commit()

            # 啟動心跳執行緒
            stop_heartbeat_event = threading.Event()
            hb_thread = threading.Thread(
                target=_heartbeat_worker, 
                args=(job.id, stop_heartbeat_event),
                name=f"Job-{job.id}-Heartbeat",
                daemon=True
            )
            hb_thread.start()

            try:
                # 呼叫對應的腳本
                logger.info(f"正在執行任務: {job.name} (類型: {job.task_type}, 備註: {job.remarks})")
                executor_func(remarks=job.remarks)
            finally:
                # 確保心跳執行緒停止
                stop_heartbeat_event.set()
                hb_thread.join(timeout=2)
            
            # 執行成功：更新狀態與耗時
            end_time = _now_taipei()
            duration = (end_time - start_time).total_seconds()
            
            # 重新取得 job (防止 Session 斷開)
            job = db.query(Job).filter(Job.id == job_id).first()
            job.status = "completed"
            job.completion_time = end_time
            job.duration = duration
            db.commit()
            logger.info(f"任務執行成功: {job.name}，耗時: {duration:.2f} 秒")
            
            # 處理週期任務的自動 Reschedule
            reschedule_job(db, job)
            
        except Exception as e:
            logger.exception(f"Job ID {job_id} 執行失敗")
            end_time = _now_taipei()
            duration = (end_time - start_time).total_seconds() if 'start_time' in locals() else 0.0
            
            try:
                db.rollback()
                job = db.query(Job).filter(Job.id == job_id).first()
                if job:
                    job.status = "failed"
                    job.completion_time = end_time
                    job.duration = duration
                    error_msg = f"Error: {str(e)}"
                    job.remarks = f"{error_msg} | {job.remarks or ''}"[:500]  # 限制長度以防溢位
                    db.commit()
                    
                    # 即使失敗，週期任務也需 Reschedule，否則排程會中斷
                    reschedule_job(db, job)
            except Exception as db_err:
                logger.error(f"更新 Job ID {job_id} 失敗狀態時發生 DB 錯誤: {db_err}")
                
        finally:
            job_queue.task_done()
            db.close()

    logger.info(f"Worker-{worker_id} 已安全退出")


def _strip_system_error_prefix(remarks: str) -> str:
    """移除重試與逾時過程附加的系統錯誤前綴，保留原始任務參數。"""
    clean_remarks = (remarks or "").strip()
    error_prefixes = ("Error:", "Heartbeat timeout:", "系統重啟")
    while any(clean_remarks.startswith(prefix) for prefix in error_prefixes):
        if " | " in clean_remarks:
            clean_remarks = clean_remarks.split(" | ", 1)[-1].strip()
        else:
            clean_remarks = ""
            break
    return clean_remarks


def reschedule_job(db: Session, job: Job):
    """
    若是週期任務，自動新增下一次的 pending 排程（含過期多日對齊防補跑風暴與防重複檢查）。
    """
    if job.interval_days and job.interval_days >= 1:
        now = _now_taipei()
        base_trigger = job.trigger_time or now
        next_trigger = base_trigger + timedelta(days=job.interval_days)
        if next_trigger <= now:
            aligned = now.replace(
                hour=base_trigger.hour,
                minute=base_trigger.minute,
                second=base_trigger.second,
                microsecond=base_trigger.microsecond,
            )
            if aligned <= now:
                aligned += timedelta(days=1)
            next_trigger = aligned
        
        # 檢查是否已存在未執行的同類型排程，避免重複建立
        exists = db.query(Job).filter(
            Job.task_type == job.task_type,
            Job.status.in_(["pending", "queued"]),
            Job.interval_days == job.interval_days,
            Job.trigger_time == next_trigger
        ).first()
        
        if not exists:
            clean_remarks = _strip_system_error_prefix(job.remarks)
                
            next_job = Job(
                name=job.name,
                status="pending",
                trigger_type="auto",
                trigger_time=next_trigger,
                task_type=job.task_type,
                interval_days=job.interval_days,
                remarks=clean_remarks
            )
            db.add(next_job)
            db.commit()
            logger.info(f"已自動新增週期任務: {job.name} (下次觸發時間: {next_trigger})")

def watcher_loop():
    """
    Watcher 執行緒主迴圈：監控執行中心跳逾時（並續排週期任務），
    並依 Worker 容量限制與清單前置依賴將到期 pending 任務送入 queued 佇列。
    """
    logger.info("Watcher 執行緒啟動完成")
    while not stop_event.is_set():
        db = get_db_session()
        try:
            now = _now_taipei()
            
            # 1. 僅偵測真正處於 "running" 且 last_heartbeat 超過閾值的任務（queued 不計執行超時）
            stale_threshold = now - timedelta(minutes=RUNNING_HEARTBEAT_TIMEOUT_MINUTES)
            stale_jobs = db.query(Job).filter(
                Job.status == "running",
                Job.last_heartbeat.isnot(None),
                Job.last_heartbeat < stale_threshold
            ).all()
            
            for stale_job in stale_jobs:
                stale_job.status = "failed"
                stale_job.completion_time = now
                stale_job.remarks = f"Heartbeat timeout: 任務已卡死且超過 {RUNNING_HEARTBEAT_TIMEOUT_MINUTES} 分鐘無心跳 | {stale_job.remarks or ''}"[:500]
                logger.error(f"偵測到任務卡死 (ID: {stale_job.id}, Name: {stale_job.name})，已強制標記為 failed")
            
            if stale_jobs:
                db.commit()
                # 核心修復：逾時標記 failed 後仍必須續排定期任務，避免自動化排程中斷
                for stale_job in stale_jobs:
                    try:
                        reschedule_job(db, stale_job)
                    except Exception as re_err:
                        logger.error(f"逾時任務 ID {stale_job.id} 續排失敗: {re_err}")
                        db.rollback()

            # 2. 撈出所有 trigger_time <= now 且狀態為 pending 的任務
            due_jobs = db.query(Job).filter(
                Job.status == "pending",
                Job.trigger_time <= now
            ).order_by(Job.trigger_time.asc()).all()
            
            # 3. 獲取目前所有已入隊或正在執行的任務，落實佇列容量節流
            in_flight_jobs = db.query(Job).filter(Job.status.in_(["queued", "running"])).all()
            active_task_types = {j.task_type for j in in_flight_jobs}
            due_task_types = {j.task_type for j in due_jobs}
            max_in_flight = max(1, _configured_num_workers * 2)
            current_in_flight = len(in_flight_jobs)
            
            for job in due_jobs:
                if current_in_flight >= max_in_flight:
                    logger.info(
                        f"佇列已達上限 ({current_in_flight}/{max_in_flight})，"
                        f"暫緩調度 Job ID {job.id} ({job.name}) 保留為 pending"
                    )
                    break

                # 前置依賴檢查：若同市場清單更新任務正在處理、排隊或已到期，暫緩下游任務優先讓清單先執行
                prereqs = LIST_DEPENDENCY_MAP.get(job.task_type, set())
                blocking_prereqs = prereqs.intersection(active_task_types.union(due_task_types))
                if blocking_prereqs:
                    logger.info(
                        f"任務 ID {job.id} ({job.name}) 等待前置清單任務 {sorted(blocking_prereqs)} 完成，暫緩調度"
                    )
                    continue

                # 判定當前任務類型是否與任何正在執行或已入隊的任務衝突
                conflict = False
                for group in MUTEX_GROUPS:
                    if job.task_type in group:
                        intersect = group.intersection(active_task_types)
                        if intersect:
                            conflict = True
                            logger.info(f"任務 ID {job.id} ({job.name}, 類型: {job.task_type}) 由於同性質任務 {list(intersect)} 正在處理，暫緩本次調度")
                            break
                
                if conflict:
                    continue
                    
                # 無衝突且有容量：標記為 queued（Worker 領取時才轉 running 與計心跳）
                job.status = "queued"
                db.commit()
                
                active_task_types.add(job.task_type)
                current_in_flight += 1
                
                job_queue.put(job.id)
                logger.info(f"Watcher 已將 Job ID {job.id} ({job.name}) 送入排隊佇列 (status=queued)")
                
        except Exception as e:
            logger.error(f"Watcher 掃描任務失敗: {e}")
            try:
                db.rollback()
            except:
                pass
        finally:
            db.close()
            
        # 每 10 秒掃描一次資料庫
        time.sleep(10)
        
    logger.info("Watcher 執行緒已安全退出")

def start_scheduler(num_workers: int = 2):
    """
    啟動排程器守護執行緒 (Watcher 與 Workers)
    """
    global watcher_thread, worker_threads, stop_event, _configured_num_workers
    
    if watcher_thread is not None and watcher_thread.is_alive():
        logger.warning("排程器已在運行中，忽略啟動要求")
        return
        
    _configured_num_workers = max(1, int(num_workers))
    stop_event.clear()
    
    # 啟動時先將卡住的 running 任務進行恢復 (改為 failed)
    _recover_stale_running_jobs()
    
    # 啟動 Watcher
    watcher_thread = threading.Thread(target=watcher_loop, name="JobWatcher", daemon=True)
    watcher_thread.start()
    
    # 啟動 Workers
    worker_threads = []
    for i in range(num_workers):
        t = threading.Thread(target=worker_loop, args=(i+1,), name=f"JobWorker-{i+1}", daemon=True)
        t.start()
        worker_threads.append(t)
        
    logger.info(f"排程器啟動成功，包含 1 個 Watcher 和 {num_workers} 個 Workers")

def stop_scheduler():
    """
    停止排程器，通知所有執行緒優雅退出
    """
    global watcher_thread, worker_threads
    
    if watcher_thread is None:
        logger.warning("排程器並未運行")
        return
        
    logger.info("正在停止排程器...")
    stop_event.set()
    
    # 等待 Watcher 退出
    if watcher_thread:
        watcher_thread.join(timeout=5)
        
    # 等待 Workers 退出
    for t in worker_threads:
        t.join(timeout=5)
        
    watcher_thread = None
    worker_threads = []
    logger.info("排程器已完全停止")
