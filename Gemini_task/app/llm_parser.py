import os
import json
import logging
from datetime import datetime, date
import httpx
from pydantic import BaseModel, Field
from typing import Optional

from google import genai
from google.genai import types

from .database import SessionLocal
from .models import LlmUsage

logger = logging.getLogger("scheduler.llm")

# 限制每日最大 LLM 呼叫次數
DAILY_LIMIT = 50

class TaskParseResult(BaseModel):
    task_type: str = Field(description="必須是以下其中之一：'tw_stock_cost' (台股股價更新)、'us_stock_cost' (美股股價更新)、'tw_stock_price_only' (更新全台灣股價)、'us_stock_price_only' (更新全美國股價)、'fundamental_update' (更新台美股基本面與財報)、'tw_fundamental_update' (更新台股基本面與財報)、'us_fundamental_update' (更新美股基本面、財報與 SEC XBRL)、'twse_investor' (台股上市三大法人)、'tpex_investor' (台股上櫃三大法人)、'us_investor' (美股三大法人持股)、'tw_margin_sync' (台股上市櫃融資融券同步)、'tdcc_distribution' (台股集保大戶股權分散表每週更新)、'sec_13f_sync' (美股機構 SEC 13F 持倉同步)、'tw_listed_list_update' (台灣上市公司清單更新)、'tw_otc_list_update' (台灣上櫃公司清單更新)、'us_stock_list_update' (美國上市公司清單更新)、'sync_notebooklm' (同步 NotebookLM 知識庫)、'update_macro_data_us' (更新美國總體經濟數據)、'update_macro_data_tw' (更新台灣總體經濟數據)、'daily_news_update' (更新當日所有新聞並進行 AI 分析)、'tw_news_daily' (更新當日台股新聞並進行 AI 分析)、'us_news_daily' (更新當日美股新聞並進行 AI 分析)")
    name: str = Field(description="此任務的中文名稱，描述要執行的操作，例如：'手動更新台股 2330 股價' 或 '每日定時更新當日新聞與 AI 分析'")
    interval_days: Optional[int] = Field(None, description="週期天數（若是單次執行任務，請填 null 或 0；如果是每天定時更新填 1，每 3 天更新一次填 3）")
    remarks: Optional[str] = Field(None, description="解析出的股票代碼清單，多個以半形逗號分隔，例如 '2330' 或 'AAPL,NVDA'。若為更新所有新聞或無特定股票代碼則填 null")
    trigger_time: Optional[str] = Field(None, description="預計觸發時間，格式必須為 YYYY-MM-DD HH:MM:SS。若是立刻執行或未指定時間，則填 null")

def _load_usage_tracker():
    """載入 Django 端全域 MySQL/Redis 用量追蹤服務（解決生產容器 :ro 掛載 SQLite 寫入衝突）。"""
    try:
        from llm_wiki.services import usage_tracker
        return usage_tracker
    except Exception:
        return None


def check_and_increment_quota() -> bool:
    """
    檢查今日 LLM 呼叫是否允許執行：優先使用 Django 全域 MySQL/Redis 配額控管，
    若於獨立排程模式運行則回退至本地 SQLite 計數。
    """
    tracker = _load_usage_tracker()
    if tracker is not None:
        try:
            q = tracker.check_quota("fast")
            return bool(q.get("allowed", True))
        except Exception as exc:
            logger.warning(f"檢查全域 AI 配額失敗，回退本地檢查: {exc}")

    today_date = date.today()
    db = SessionLocal()
    try:
        usage = db.query(LlmUsage).filter(LlmUsage.date == today_date).first()
        if usage and usage.count >= DAILY_LIMIT:
            logger.warning(f"今日 LLM 呼叫已達上限 ({usage.count}/{DAILY_LIMIT} 次)")
            return False
        return True
    except Exception as e:
        logger.error(f"檢查配額失敗: {e}")
        return True
    finally:
        db.close()

def record_usage_success(
    provider: str = "gemini",
    model_id: str = "scheduler-parser",
    usage_metadata: Optional[dict] = None,
):
    """
    呼叫 LLM 成功後記錄使用次數與 Token 用量至全域帳本（MySQL）與本地排程表（若可寫）。
    """
    tracker = _load_usage_tracker()
    if tracker is not None:
        try:
            tracker.record_ai_usage(
                source_module="scheduler",
                provider=provider,
                model_id=model_id,
                task_type="fast",
                usage_metadata=usage_metadata or {},
                success=True,
            )
        except Exception as exc:
            logger.warning(f"寫入全域 AI 用量帳本失敗 (非阻斷): {exc}")

    today_date = date.today()
    db = SessionLocal()
    try:
        usage = db.query(LlmUsage).filter(LlmUsage.date == today_date).first()
        if not usage:
            usage = LlmUsage(date=today_date, count=1)
            db.add(usage)
        else:
            usage.count += 1
        db.commit()
        logger.info(f"LLM 呼叫成功，今日累計次數: {usage.count}/{DAILY_LIMIT}")
    except Exception as e:
        logger.warning(f"本地 SQLite 記錄略過 (可能處於唯讀掛載環境): {e}")
        db.rollback()
    finally:
        db.close()

def get_current_usage_count() -> int:
    """
    取得今日已使用的 LLM 呼叫次數（優先彙整全域 MySQL 今日雲端次數）。
    """
    tracker = _load_usage_tracker()
    if tracker is not None:
        try:
            metrics = tracker.get_dashboard_metrics()
            return int(metrics.get("today", {}).get("requests", 0))
        except Exception:
            pass

    today_date = date.today()
    db = SessionLocal()
    try:
        usage = db.query(LlmUsage).filter(LlmUsage.date == today_date).first()
        return usage.count if usage else 0
    except Exception:
        return 0
    finally:
        db.close()

def _load_adaptive_registry():
    """載入共享的自適應模型註冊中心（支援 Docker 與獨立執行模式）"""
    try:
        from stock_Django.llm_adapters import AdaptiveModelRegistry
        return AdaptiveModelRegistry
    except ImportError:
        import sys
        demo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "demo"))
        if os.path.isdir(demo_dir) and demo_dir not in sys.path:
            sys.path.insert(0, demo_dir)
        try:
            from stock_Django.llm_adapters import AdaptiveModelRegistry
            return AdaptiveModelRegistry
        except ImportError:
            return None


def _get_ollama_base_url() -> str:
    env_url = os.getenv("OLLAMA_BASE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    if os.path.exists("/.dockerenv"):
        return "http://host.docker.internal:11434"
    return "http://127.0.0.1:11434"


def parse_task_with_gemini(prompt: str, api_key: str) -> dict:
    """
    透過自適應探索之雲端 Gemini 模型進行結構化排程解析，失敗時自動順延切換候選模型
    """
    client = genai.Client(api_key=api_key)
    registry = _load_adaptive_registry()
    pref_model = os.getenv("GEMINI_SCHEDULER_MODEL", "").strip() or None

    if registry is not None:
        candidate_ids = [
            d.model_id
            for d in registry.get_gemini_candidates(
                api_key=api_key,
                task_type="fast",
                preferred_model=pref_model,
            )
        ]
    else:
        candidate_ids = [pref_model] if pref_model else []
        candidate_ids.extend(["gemini-flash-latest", "gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash"])

    current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    system_instruction = f"""
    你是一個工作排程分析助手。
    請分析使用者的自然語言輸入，並將其解析為對應的排程任務資訊。
    目前系統的基準時間為: {current_time_str}。
    如果使用者提到的時間是相對的（例如「明天早上 9 點」、「下週一」），請以此基準時間計算出絕對時間並格式化為 YYYY-MM-DD HH:MM:SS。
    若未指定時間或指明「立刻」、「現在」，trigger_time 欄位請務必填 null。
    注意：
    - 台股代號一般為 4 位數字（如 2330）。
    - 美股代號為英文字母（如 AAPL, TSLA, NVDA）。
    - 任務類型 (task_type) 必須嚴格限定為:
      1. 'tw_stock_cost' (更新台股股價)
      2. 'us_stock_cost' (更新美股股價)
      3. 'tw_stock_price_only' (更新全台灣股價)
      4. 'us_stock_price_only' (更新全美國股價)
      5. 'twse_investor' (更新台股上市三大法人)
      6. 'tpex_investor' (更新台股上櫃三大法人)
      7. 'us_investor' (更新美股三大法人持股)
      8. 'tw_listed_list_update' (台灣上市公司清單更新)
      9. 'tw_otc_list_update' (台灣上櫃公司清單更新)
      10. 'us_stock_list_update' (美國上市公司清單更新)
      11. 'sync_notebooklm' (同步 NotebookLM 知識庫，可確認有無新筆記內容並下載建立索引，備註中可指定篩選特定的筆記本標題或 ID)
      12. 'update_macro_data_us' (更新美國總體經濟數據)
      13. 'update_macro_data_tw' (更新台灣總體經濟數據)
      14. 'daily_news_update' (定時或單次更新當天日期的所有台美股新聞並進行 AI 新聞分析)
      15. 'tw_news_daily' (定時或單次更新當天日期的台股新聞並進行 AI 新聞分析)
      16. 'us_news_daily' (定時或單次更新當天日期的美股新聞並進行 AI 新聞分析)
      17. 'tw_margin_sync' (同步台股上市與上櫃融資融券餘額)
      18. 'tdcc_distribution' (更新台股集保大戶股權分散表)
      19. 'sec_13f_sync' (同步美股 10 大機構 SEC 13F 季度持倉)
      20. 'fundamental_update' (更新台股與美股股票基本面指標、PE/PB 與財報數據)
      21. 'tw_fundamental_update' (更新台股股票基本面指標、PE/PB 與季報財報)
      22. 'us_fundamental_update' (更新美股股票基本面指標、財報與 SEC XBRL)
    - 若使用者提到「每天/每日」特定時間執行（例如「每天晚上 8 點更新當天所有新聞」），請將 interval_days 設為 1，並計算下一個到達該時間點的 YYYY-MM-DD HH:MM:SS 作為 trigger_time。
    """

    last_error: Optional[Exception] = None
    for model_id in candidate_ids:
        try:
            logger.info(f"發送請求至雲端 Gemini ({model_id})...")
            response = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=TaskParseResult,
                    temperature=0.1,
                ),
            )
            result = json.loads(response.text)
            usage_meta = getattr(response, "usage_metadata", None)
            if usage_meta is not None:
                result["_usage_meta"] = {
                    "promptTokenCount": int(getattr(usage_meta, "prompt_token_count", 0) or 0),
                    "candidatesTokenCount": int(getattr(usage_meta, "candidates_token_count", 0) or 0),
                    "thoughtsTokenCount": int(getattr(usage_meta, "thoughts_token_count", 0) or 0),
                    "totalTokenCount": int(getattr(usage_meta, "total_token_count", 0) or 0),
                }
            result["_model_id"] = model_id
            logger.info(f"Gemini ({model_id}) 解析成功: {result}")
            return result
        except Exception as err:
            last_error = err
            logger.warning(f"Gemini ({model_id}) 解析失敗 ({err})，嘗試下一個可用模型...")

    raise RuntimeError(f"所有 Gemini 候選模型均解析失敗: {last_error}")


def parse_task_with_ollama(prompt: str) -> dict:
    """
    透過自適應探索本地 Ollama 已安裝模型進行排程解析 (支援容器 host.docker.internal 連線)
    """
    base_url = _get_ollama_base_url()
    registry = _load_adaptive_registry()
    if registry is not None:
        candidate_ids = [d.model_id for d in registry.get_ollama_candidates(base_url=base_url)]
    else:
        pref = os.getenv("OLLAMA_MODEL", "").strip()
        candidate_ids = [pref] if pref else ["gemma4:e4b"]

    logger.info(f"雲端 Gemini 呼叫失敗，啟用本地 Ollama 自適應備援 ({base_url}, 候選={candidate_ids[:3]})...")

    current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    system_prompt = f"""
    你是一個工作排程分析助手。請分析使用者的自然語言輸入，並將其解析為對應的排程任務 JSON 資訊。
    目前系統的基準時間為: {current_time_str}。
    請依此基準時間計算相對時間並格式化為 YYYY-MM-DD HH:MM:SS，若未提及時間或說立刻，trigger_time 設為 null。

    你必須回傳一個合法的 JSON 物件，格式如下，且不得包含額外的 Markdown 標籤或說明文字：
    {{
      "task_type": "tw_stock_cost | us_stock_cost | tw_stock_price_only | us_stock_price_only | fundamental_update | tw_fundamental_update | us_fundamental_update | twse_investor | tpex_investor | us_investor | tw_listed_list_update | tw_otc_list_update | us_stock_list_update | sync_notebooklm | update_macro_data_us | update_macro_data_tw | daily_news_update | tw_news_daily | us_news_daily",
      "name": "任務描述名稱",
      "interval_days": 週期天數整數或 null,
      "remarks": "代號列表、篩選關鍵字或 null",
      "trigger_time": "YYYY-MM-DD HH:MM:SS 或 null"
    }}
    """

    url = f"{base_url}/api/generate"
    disable_thinking = os.getenv("OLLAMA_DISABLE_THINKING", "true").strip().lower() in ("true", "1", "yes")
    last_error: Optional[Exception] = None
    result = None

    for model_id in candidate_ids:
        payload = {
            "model": model_id,
            "prompt": f"{system_prompt}\n\n使用者輸入: {prompt}\n\nJSON 輸出:\n",
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 4096},
        }
        if disable_thinking:
            payload["think"] = False

        try:
            resp = httpx.post(url, json=payload, timeout=60)
            if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
                payload.pop("think", None)
                resp = httpx.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            resp_data = resp.json()
            response_text = (resp_data.get("response") or "").strip()
            result = json.loads(response_text)
            logger.info(f"Ollama ({model_id}) 解析成功: {result}")
            break
        except Exception as err:
            last_error = err
            logger.warning(f"Ollama ({model_id}) 解析失敗 ({err})，嘗試下一個本地模型...")

    if result is None:
        raise RuntimeError(f"所有本地 Ollama 模型均解析失敗: {last_error}")
    
    # 進行資料欄位格式安全校驗，防止 Ollama 隨機命名
    valid_keys = {"task_type", "name", "interval_days", "remarks", "trigger_time"}
    for k in list(result.keys()):
        if k not in valid_keys:
            result.pop(k)
            
    allowed_task_types = {
        "tw_stock_cost", "us_stock_cost", "tw_stock_price_only", "us_stock_price_only",
        "fundamental_update", "tw_fundamental_update", "us_fundamental_update",
        "twse_investor", "tpex_investor", "us_investor",
        "tw_listed_list_update", "tw_otc_list_update", "us_stock_list_update",
        "sync_notebooklm", "update_macro_data_us", "update_macro_data_tw",
        "daily_news_update", "tw_news_daily", "us_news_daily"
    }
    # 預設補齊與白名單校驗缺漏欄位
    if result.get("task_type") not in allowed_task_types:
        lower_prompt = prompt.lower()
        if "基本面" in prompt or "財報" in prompt or "fundamental" in lower_prompt:
            has_both = "台美" in prompt or "全市場" in prompt
            has_tw = "台股" in prompt or "台灣" in prompt or "臺股" in prompt or "臺灣" in prompt
            has_us = "美股" in prompt or "美國" in prompt
            if has_both or (has_tw and has_us):
                result["task_type"] = "fundamental_update"
            elif has_tw:
                result["task_type"] = "tw_fundamental_update"
            elif has_us:
                result["task_type"] = "us_fundamental_update"
            else:
                result["task_type"] = "fundamental_update"
        elif "新聞" in prompt or "news" in lower_prompt:
            result["task_type"] = "daily_news_update"
        else:
            result["task_type"] = "tw_stock_cost"
    if not result.get("name"):
        result["name"] = f"LLM 解析任務 - {result['task_type']}"
    if result.get("interval_days") is not None:
        try:
            iv = int(result["interval_days"])
            result["interval_days"] = iv if iv >= 1 else None
        except (ValueError, TypeError):
            result["interval_days"] = None
        
    return result

def parse_natural_language_task(prompt: str) -> dict:
    """
    主要對外介面：
    1. 檢查今日呼叫額度
    2. 優先嘗試 Gemini 3.5 Flash
    3. 若失敗則嘗試本地 Ollama 備援
    """
    # 檢查是否超出每日額度
    if not check_and_increment_quota():
        raise Exception(f"今日 LLM 呼叫次數已達到上限 ({DAILY_LIMIT} 次)，暫停服務。")
        
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        logger.warning("未偵測到環境變數 GEMINI_API_KEY，直接採用 Ollama 備援方案。")
        try:
            result = parse_task_with_ollama(prompt)
            record_usage_success(provider="ollama", model_id=os.getenv("OLLAMA_MODEL", "gemma4:e4b"))
            return result
        except Exception as err:
            raise Exception(f"Ollama 解析也發生錯誤: {err}")
            
    try:
        # 1. 嘗試雲端 Gemini
        result = parse_task_with_gemini(prompt, api_key)
        used_model = result.pop("_model_id", "gemini-flash-latest")
        used_meta = result.pop("_usage_meta", {})
        record_usage_success(provider="gemini", model_id=used_model, usage_metadata=used_meta)
        return result
    except Exception as gemini_err:
        logger.error(f"雲端 Gemini 呼叫異常: {gemini_err}")
        # 2. 嘗試本地 Ollama Fallback
        try:
            result = parse_task_with_ollama(prompt)
            record_usage_success(provider="ollama", model_id=os.getenv("OLLAMA_MODEL", "gemma4:e4b"))
            return result
        except Exception as ollama_err:
            raise Exception(f"雲端 Gemini 與本地 Ollama 均無法解析。Gemini 錯誤: {gemini_err} | Ollama 錯誤: {ollama_err}")
