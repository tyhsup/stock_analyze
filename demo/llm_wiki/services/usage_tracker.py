# -*- coding: utf-8 -*-
"""
全域 AI 用量追蹤、滑動視窗限流與儀表板統計服務 (AI Usage Tracker)
整合 MySQL 持久化帳本與 Redis 原子計數器，支援多模型 Token/RPD/RPM/TPM 與預算控管。
"""

import logging
import os
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, Deque, Dict, List, Optional, Tuple

from django.db.models import Count, Sum
from django.utils import timezone

logger = logging.getLogger(__name__)

# 每百萬 Tokens 預估費率表 (USD / 1M Tokens，依 Gemini Paid Tier 標準級距參考)
MODEL_PRICING_PER_1M: Tuple[Tuple[str, Decimal, Decimal], ...] = (
    ("hydrogen", Decimal("1.25"), Decimal("10.00")),
    ("pro", Decimal("1.25"), Decimal("10.00")),
    ("carbon", Decimal("0.60"), Decimal("3.50")),
    ("flash-lite", Decimal("0.075"), Decimal("0.30")),
    ("neon", Decimal("0.15"), Decimal("0.60")),
    ("argon", Decimal("0.15"), Decimal("0.60")),
    ("flash", Decimal("0.15"), Decimal("0.60")),
    ("gemma-4", Decimal("0.10"), Decimal("0.40")),
)

_MEM_LOCK = threading.Lock()
_MEM_RPM_EVENTS: Deque[Tuple[float, int]] = deque(maxlen=5000)
_REDIS_CLIENT = None
_REDIS_CHECKED = False


def _get_redis():
    """取得 Redis 連線實例（失敗時靜默降級至進程內滑動視窗）。"""
    global _REDIS_CLIENT, _REDIS_CHECKED
    if _REDIS_CLIENT is not None:
        return _REDIS_CLIENT
    if _REDIS_CHECKED:
        return None
    _REDIS_CHECKED = True
    try:
        import redis
        candidates = [
            os.getenv("REDIS_URL"),
            os.getenv("CELERY_BROKER_URL"),
            "redis://redis:6379/0",
            "redis://127.0.0.1:6379/0",
        ]
        for url in candidates:
            if not url:
                continue
            try:
                client = redis.Redis.from_url(url, socket_timeout=1.0, socket_connect_timeout=1.0)
                client.ping()
                _REDIS_CLIENT = client
                return _REDIS_CLIENT
            except Exception:
                continue
    except Exception as exc:
        logger.debug(f"[AiUsageTracker] Redis 不可用，切換為本地滑動視窗: {exc}")
    return None


def _env_int_val(name: str, default: int, min_val: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(min_val, int(str(raw).strip()))
    except (ValueError, TypeError):
        return default


def _env_decimal_val(name: str, default: str) -> Decimal:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return Decimal(default)
    try:
        val = Decimal(str(raw).strip())
        return val if val >= Decimal("0") else Decimal(default)
    except Exception:
        return Decimal(default)


def estimate_cost_usd(
    provider: str,
    model_id: str,
    prompt_tokens: int,
    candidates_tokens: int,
    thoughts_tokens: int = 0,
) -> Decimal:
    """依據模型家族與 Token 數量計算預估 USD 成本。"""
    if (provider or "").lower() != "gemini":
        return Decimal("0.000000")

    low = (model_id or "").lower()
    in_rate = Decimal("0.30")
    out_rate = Decimal("1.20")
    for pattern, r_in, r_out in MODEL_PRICING_PER_1M:
        if pattern in low:
            in_rate = r_in
            out_rate = r_out
            break

    million = Decimal("1000000")
    output_total = Decimal(max(0, candidates_tokens) + max(0, thoughts_tokens))
    prompt_dec = Decimal(max(0, prompt_tokens))
    cost = (prompt_dec / million) * in_rate + (output_total / million) * out_rate
    return cost.quantize(Decimal("0.000001"))


def get_or_create_quota_config():
    """取得或初始化全域 AI 配額設定（單例）。"""
    from llm_wiki.models import AiQuotaConfig

    cfg = AiQuotaConfig.objects.order_by("id").first()
    if cfg is not None:
        return cfg

    return AiQuotaConfig.objects.create(
        tier_name=os.getenv("AI_PAID_TIER", "Paid Tier 1").strip() or "Paid Tier 1",
        daily_request_limit=_env_int_val("AI_DAILY_REQUEST_LIMIT", 1500),
        daily_token_limit=_env_int_val("AI_DAILY_TOKEN_LIMIT", 5000000),
        rpm_limit=_env_int_val("AI_RPM_LIMIT", 60),
        tpm_limit=_env_int_val("AI_TPM_LIMIT", 1000000),
        daily_budget_usd=_env_decimal_val("AI_DAILY_BUDGET_USD", "5.0000"),
        warning_pct=80,
        degrade_pct=95,
        hard_stop_pct=100,
    )


def update_quota_config(payload: Dict[str, Any]):
    """更新 AI 配額設定，並對輸入欄位實施數值邊界防禦。"""
    cfg = get_or_create_quota_config()
    if "tier_name" in payload and str(payload["tier_name"]).strip():
        cfg.tier_name = str(payload["tier_name"]).strip()[:50]
    if "daily_request_limit" in payload:
        cfg.daily_request_limit = max(1, min(1000000, int(payload["daily_request_limit"])))
    if "daily_token_limit" in payload:
        cfg.daily_token_limit = max(1000, min(500000000, int(payload["daily_token_limit"])))
    if "rpm_limit" in payload:
        cfg.rpm_limit = max(1, min(10000, int(payload["rpm_limit"])))
    if "tpm_limit" in payload:
        cfg.tpm_limit = max(1000, min(50000000, int(payload["tpm_limit"])))
    if "daily_budget_usd" in payload:
        budget = Decimal(str(payload["daily_budget_usd"]))
        if not budget.is_finite():
            raise ValueError("預算數值無效")
        cfg.daily_budget_usd = max(Decimal("0.0100"), min(Decimal("10000.0000"), budget))
    if "warning_pct" in payload:
        cfg.warning_pct = max(10, min(95, int(payload["warning_pct"])))
    if "degrade_pct" in payload:
        cfg.degrade_pct = max(cfg.warning_pct, min(99, int(payload["degrade_pct"])))
    if "hard_stop_pct" in payload:
        cfg.hard_stop_pct = max(cfg.degrade_pct, min(100, int(payload["hard_stop_pct"])))
    cfg.save()
    return cfg


def _get_minute_window_usage() -> Tuple[int, int]:
    """取得目前分鐘視窗的 RPM 與 TPM（優先讀取 Redis，無 Redis 時讀本地視窗）。"""
    r = _get_redis()
    now = time.time()
    bucket = time.strftime("%Y%m%d%H%M", time.gmtime(now))
    if r is not None:
        try:
            rpm_raw = r.get(f"ai:rpm:{bucket}")
            tpm_raw = r.get(f"ai:tpm:{bucket}")
            return int(rpm_raw or 0), int(tpm_raw or 0)
        except Exception:
            pass

    cutoff = now - 60.0
    with _MEM_LOCK:
        while _MEM_RPM_EVENTS and _MEM_RPM_EVENTS[0][0] < cutoff:
            _MEM_RPM_EVENTS.popleft()
        rpm = len(_MEM_RPM_EVENTS)
        tpm = sum(tok for _, tok in _MEM_RPM_EVENTS)
        return rpm, tpm


def _record_minute_window(tokens: int):
    now = time.time()
    bucket = time.strftime("%Y%m%d%H%M", time.gmtime(now))
    r = _get_redis()
    if r is not None:
        try:
            pipe = r.pipeline()
            pipe.incrby(f"ai:rpm:{bucket}", 1)
            pipe.expire(f"ai:rpm:{bucket}", 90)
            pipe.incrby(f"ai:tpm:{bucket}", max(0, int(tokens)))
            pipe.expire(f"ai:tpm:{bucket}", 90)
            pipe.execute()
            return
        except Exception:
            pass

    with _MEM_LOCK:
        _MEM_RPM_EVENTS.append((now, max(0, int(tokens))))


def _get_today_cloud_totals() -> Dict[str, Any]:
    """統計今日雲端（Gemini）總請求數、Token 數與預估金額。"""
    from llm_wiki.models import AiUsageLog

    today = timezone.localdate()
    agg = AiUsageLog.objects.filter(usage_date=today, provider="gemini").aggregate(
        requests=Count("id"),
        prompt_tokens=Sum("prompt_tokens"),
        candidates_tokens=Sum("candidates_tokens"),
        thoughts_tokens=Sum("thoughts_tokens"),
        total_tokens=Sum("total_tokens"),
        cost_usd=Sum("estimated_cost_usd"),
    )
    return {
        "requests": int(agg["requests"] or 0),
        "prompt_tokens": int(agg["prompt_tokens"] or 0),
        "candidates_tokens": int(agg["candidates_tokens"] or 0),
        "thoughts_tokens": int(agg["thoughts_tokens"] or 0),
        "total_tokens": int(agg["total_tokens"] or 0),
        "cost_usd": float(agg["cost_usd"] or Decimal("0")),
    }


def check_quota(task_type: str = "reasoning") -> Dict[str, Any]:
    """
    檢查當前是否允許呼叫 Google 雲端模型，並依比例回傳健康狀態與降級策略：
    - ok: 正常使用指定模型
    - warning: 達黃燈警戒（預設 80%）
    - degrade_to_fast: 達降級門檻（預設 95%），建議改用高性價比 Flash 模型
    - blocked: 達 100% 硬上限或 RPM/TPM 滿載，阻斷雲端並改走本地 Ollama
    """
    try:
        cfg = get_or_create_quota_config()
        totals = _get_today_cloud_totals()
        rpm_now, tpm_now = _get_minute_window_usage()
    except Exception as exc:
        logger.warning(f"[AiUsageTracker] 讀取配額狀態失敗，安全放行: {exc}")
        return {
            "allowed": True,
            "status": "ok",
            "recommended_track": task_type,
            "max_pct": 0.0,
            "tier_name": "Paid Tier 1",
            "message": "配額統計初始化中",
        }

    rpd_pct = (totals["requests"] / cfg.daily_request_limit * 100.0) if cfg.daily_request_limit > 0 else 0.0
    tpd_pct = (totals["total_tokens"] / cfg.daily_token_limit * 100.0) if cfg.daily_token_limit > 0 else 0.0
    budget_limit = float(cfg.daily_budget_usd) if cfg.daily_budget_usd else 0.0
    budget_pct = (totals["cost_usd"] / budget_limit * 100.0) if budget_limit > 0 else 0.0
    rpm_pct = (rpm_now / cfg.rpm_limit * 100.0) if cfg.rpm_limit > 0 else 0.0
    tpm_pct = (tpm_now / cfg.tpm_limit * 100.0) if cfg.tpm_limit > 0 else 0.0

    daily_max_pct = max(rpd_pct, tpd_pct, budget_pct)
    minute_blocked = (rpm_now >= cfg.rpm_limit) or (tpm_now >= cfg.tpm_limit)

    if daily_max_pct >= float(cfg.hard_stop_pct) or minute_blocked:
        reason = "每分鐘 RPM/TPM 達上限" if minute_blocked else "今日配額或預算已達 100% 上限"
        return {
            "allowed": False,
            "status": "blocked",
            "recommended_track": "ollama",
            "max_pct": round(max(daily_max_pct, rpm_pct, tpm_pct), 2),
            "tier_name": cfg.tier_name,
            "message": f"{reason}，已保護性切換至本地 Ollama 模型。",
        }

    if daily_max_pct >= float(cfg.degrade_pct):
        return {
            "allowed": True,
            "status": "degrade_to_fast",
            "recommended_track": "fast",
            "max_pct": round(daily_max_pct, 2),
            "tier_name": cfg.tier_name,
            "message": f"今日用量已達 {daily_max_pct:.1f}%，已自動切換為省額 Flash 模型。",
        }

    if daily_max_pct >= float(cfg.warning_pct):
        return {
            "allowed": True,
            "status": "warning",
            "recommended_track": task_type,
            "max_pct": round(daily_max_pct, 2),
            "tier_name": cfg.tier_name,
            "message": f"今日用量已達 {daily_max_pct:.1f}%，接近設定警戒線。",
        }

    return {
        "allowed": True,
        "status": "ok",
        "recommended_track": task_type,
        "max_pct": round(daily_max_pct, 2),
        "tier_name": cfg.tier_name,
        "message": "用量正常",
    }


def record_ai_usage(
    *,
    source_module: str,
    provider: str,
    model_id: str,
    task_type: str = "reasoning",
    ticker: str = "",
    usage_metadata: Optional[Dict[str, Any]] = None,
    latency_ms: int = 0,
    success: bool = True,
    error_code: str = "",
) -> Optional[Dict[str, Any]]:
    """將單次 LLM 呼叫之 Token、成本與延遲寫入 MySQL 帳本與分鐘滑動視窗。"""
    meta = usage_metadata or {}
    prompt_tok = int(meta.get("promptTokenCount") or meta.get("prompt_tokens") or 0)
    cand_tok = int(meta.get("candidatesTokenCount") or meta.get("candidates_tokens") or 0)
    thought_tok = int(meta.get("thoughtsTokenCount") or meta.get("thoughts_tokens") or 0)
    total_tok = int(meta.get("totalTokenCount") or meta.get("total_tokens") or (prompt_tok + cand_tok + thought_tok))

    cost = estimate_cost_usd(provider, model_id, prompt_tok, cand_tok, thought_tok)
    if (provider or "").lower() == "gemini":
        _record_minute_window(total_tok)

    try:
        from llm_wiki.models import AiUsageLog

        today = timezone.localdate()
        AiUsageLog.objects.create(
            usage_date=today,
            source_module=(source_module or "ai_analysis")[:40],
            provider=(provider or "gemini")[:20],
            model_id=(model_id or "unknown")[:80],
            task_type=(task_type or "reasoning")[:20],
            ticker=(ticker or "")[:32],
            prompt_tokens=max(0, prompt_tok),
            candidates_tokens=max(0, cand_tok),
            thoughts_tokens=max(0, thought_tok),
            total_tokens=max(0, total_tok),
            estimated_cost_usd=cost,
            latency_ms=max(0, int(latency_ms)),
            success=bool(success),
            error_code=(error_code or "")[:64],
        )
    except Exception as exc:
        logger.warning(f"[AiUsageTracker] 寫入 AiUsageLog 失敗 (非阻斷): {exc}")

    return {
        "provider": provider,
        "model_id": model_id,
        "prompt_tokens": prompt_tok,
        "candidates_tokens": cand_tok,
        "thoughts_tokens": thought_tok,
        "total_tokens": total_tok,
        "estimated_cost_usd": float(cost),
        "latency_ms": int(latency_ms),
    }


def get_dashboard_metrics() -> Dict[str, Any]:
    """彙整供前端 AI 用量儀表顯示的完整指標、7 日趨勢與可用模型清單。"""
    from llm_wiki.models import AiUsageLog
    from stock_Django.llm_adapters import AdaptiveModelRegistry

    cfg = get_or_create_quota_config()
    totals = _get_today_cloud_totals()
    rpm_now, tpm_now = _get_minute_window_usage()
    quota_status = check_quota("reasoning")

    today = timezone.localdate()
    start_date = today - timedelta(days=6)

    # 今日模型分佈（含 Gemini 與 Ollama）
    model_rows = (
        AiUsageLog.objects.filter(usage_date=today)
        .values("provider", "model_id")
        .annotate(
            calls=Count("id"),
            tokens=Sum("total_tokens"),
            cost=Sum("estimated_cost_usd"),
        )
        .order_by("-tokens", "-calls")
    )
    model_breakdown = [
        {
            "provider": r["provider"],
            "model_id": r["model_id"],
            "calls": int(r["calls"] or 0),
            "tokens": int(r["tokens"] or 0),
            "cost_usd": float(r["cost"] or Decimal("0")),
        }
        for r in model_rows
    ]

    # 今日模組來源分佈
    module_rows = (
        AiUsageLog.objects.filter(usage_date=today)
        .values("source_module")
        .annotate(calls=Count("id"), tokens=Sum("total_tokens"))
        .order_by("-calls")
    )
    module_breakdown = [
        {
            "module": r["source_module"],
            "calls": int(r["calls"] or 0),
            "tokens": int(r["tokens"] or 0),
        }
        for r in module_rows
    ]

    # 近 7 日雲端用量趨勢
    daily_rows = (
        AiUsageLog.objects.filter(usage_date__gte=start_date, provider="gemini")
        .values("usage_date")
        .annotate(
            calls=Count("id"),
            tokens=Sum("total_tokens"),
            cost=Sum("estimated_cost_usd"),
        )
        .order_by("usage_date")
    )
    daily_map = {
        r["usage_date"].strftime("%Y-%m-%d"): {
            "calls": int(r["calls"] or 0),
            "tokens": int(r["tokens"] or 0),
            "cost_usd": float(r["cost"] or Decimal("0")),
        }
        for r in daily_rows
    }
    trend_7d: List[Dict[str, Any]] = []
    for i in range(6, -1, -1):
        d_str = (today - timedelta(days=i)).strftime("%Y-%m-%d")
        entry = daily_map.get(d_str, {"calls": 0, "tokens": 0, "cost_usd": 0.0})
        trend_7d.append({"date": d_str, **entry})

    # 探索目前線上雲端模型順位（未指定 GEMINI_ANALYSIS_MODEL 時依最新旗艦模型自動排序）
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    pref_reasoning = os.getenv("GEMINI_ANALYSIS_MODEL", "").strip() or None
    pref_fast = os.getenv("GEMINI_NEWS_MODEL", "").strip() or None
    reasoning_candidates = AdaptiveModelRegistry.get_gemini_candidates(
        api_key=api_key,
        task_type="reasoning",
        preferred_model=pref_reasoning,
    ) if api_key else []
    fast_candidates = AdaptiveModelRegistry.get_gemini_candidates(
        api_key=api_key,
        task_type="fast",
        preferred_model=pref_fast,
    ) if api_key else []

    budget_limit = float(cfg.daily_budget_usd) if cfg.daily_budget_usd else 0.0
    rpd_pct = round((totals["requests"] / cfg.daily_request_limit * 100.0), 2) if cfg.daily_request_limit > 0 else 0.0
    tpd_pct = round((totals["total_tokens"] / cfg.daily_token_limit * 100.0), 2) if cfg.daily_token_limit > 0 else 0.0
    budget_pct = round((totals["cost_usd"] / budget_limit * 100.0), 2) if budget_limit > 0 else 0.0
    rpm_pct = round((rpm_now / cfg.rpm_limit * 100.0), 2) if cfg.rpm_limit > 0 else 0.0
    tpm_pct = round((tpm_now / cfg.tpm_limit * 100.0), 2) if cfg.tpm_limit > 0 else 0.0

    return {
        "tier_name": cfg.tier_name,
        "status": quota_status["status"],
        "status_message": quota_status["message"],
        "max_usage_pct": quota_status["max_pct"],
        "limits": {
            "daily_request_limit": cfg.daily_request_limit,
            "daily_token_limit": cfg.daily_token_limit,
            "rpm_limit": cfg.rpm_limit,
            "tpm_limit": cfg.tpm_limit,
            "daily_budget_usd": budget_limit,
            "warning_pct": cfg.warning_pct,
            "degrade_pct": cfg.degrade_pct,
            "hard_stop_pct": cfg.hard_stop_pct,
        },
        "today": {
            "requests": totals["requests"],
            "prompt_tokens": totals["prompt_tokens"],
            "candidates_tokens": totals["candidates_tokens"],
            "thoughts_tokens": totals["thoughts_tokens"],
            "total_tokens": totals["total_tokens"],
            "cost_usd": round(totals["cost_usd"], 6),
            "rpm": rpm_now,
            "tpm": tpm_now,
            "rpd_pct": rpd_pct,
            "tpd_pct": tpd_pct,
            "budget_pct": budget_pct,
            "rpm_pct": rpm_pct,
            "tpm_pct": tpm_pct,
        },
        "models": {
            "primary_reasoning": reasoning_candidates[0].model_id if reasoning_candidates else "ollama-fallback",
            "primary_reasoning_display": reasoning_candidates[0].display_name if reasoning_candidates else "Ollama Local",
            "primary_fast": fast_candidates[0].model_id if fast_candidates else "ollama-fallback",
            "available_cloud_models": [
                {
                    "model_id": m.model_id,
                    "display_name": m.display_name,
                    "input_token_limit": m.input_token_limit,
                    "output_token_limit": m.output_token_limit,
                }
                for m in reasoning_candidates[:10]
            ],
        },
        "model_breakdown": model_breakdown,
        "module_breakdown": module_breakdown,
        "trend_7d": trend_7d,
    }
