# -*- coding: utf-8 -*-
"""
AI 股票分析平台 Views (由原 LLM Wiki 全面改寫)
具備單使用者本機 CSRF + Session 驗證、自然語言股票解析、多維度數據彙整與全域 AI 用量儀表 API。
"""

import hmac
import json
import logging
import os
import re
from functools import wraps

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_protect, ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from .models import AiAnalysisHistory
from .services.stock_ai_analyzer import generate_stock_analysis
from .services.stock_data_aggregator import aggregate_stock_bundle
from .services.stock_resolver import clean_and_normalize_text, resolve_user_intent
from .services.usage_tracker import get_dashboard_metrics, update_quota_config

logger = logging.getLogger(__name__)

_TICKER_PATTERN = re.compile(r"^[A-Za-z0-9.\-]{1,20}$")


def _passcode_required() -> bool:
    return bool(os.getenv("AI_ACCESS_PASSCODE", "").strip())


def _ensure_session_authorized(request) -> bool:
    """
    建立或檢查單使用者本機 Session 授權狀態：
    - 若未設定 AI_ACCESS_PASSCODE，於載入主頁面時自動核發有效 Session。
    - 若有設定 AI_ACCESS_PASSCODE，須先透過 unlock API 完成比對才授予授權。
    """
    if not request.session.session_key:
        request.session.create()
    if not _passcode_required():
        if not request.session.get("ai_session_authorized"):
            request.session["ai_session_authorized"] = True
            request.session.modified = True
        return True
    return bool(request.session.get("ai_session_authorized"))


def require_ai_session(view_func):
    """強制所有 API 端點驗證本機 Session 與授權標記。"""
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.session.session_key or not request.session.get("ai_session_authorized"):
            return JsonResponse(
                {"status": "error", "error": "會話未驗證或已逾時，請重新整理頁面或輸入存取驗證碼。"},
                status=401,
            )
        return view_func(request, *args, **kwargs)
    return _wrapped


@ensure_csrf_cookie
@require_GET
def wiki_home(request):
    """
    AI 股票分析主頁面（保留 wiki_home 路由名稱以維持全站導覽列與連結相容）。
    同時初始化 Django CSRF Cookie 與本機 Session。
    """
    authorized = _ensure_session_authorized(request)
    passcode_required = _passcode_required()

    metrics = {}
    try:
        metrics = get_dashboard_metrics()
    except Exception as exc:
        logger.warning(f"[AIAnalysisViews] 載入初始用量儀表失敗 (非阻斷): {exc}")

    history_rows = []
    if authorized and request.session.session_key:
        history_rows = list(
            AiAnalysisHistory.objects.filter(session_key=request.session.session_key)
            .order_by("-created_at")
            .values("id", "user_query", "resolved_symbols", "model_used", "created_at")[:12]
        )
        for item in history_rows:
            if item.get("created_at"):
                item["created_at"] = item["created_at"].strftime("%Y-%m-%d %H:%M")

    context = {
        "authorized": authorized,
        "passcode_required": passcode_required,
        "initial_metrics": metrics,
        "history_rows": history_rows,
    }
    return render(request, "llm_wiki/index.html", context)


@csrf_protect
@require_POST
def api_session_unlock(request):
    """當系統設定 AI_ACCESS_PASSCODE 時，驗證並核發單使用者 Session 授權。"""
    if not request.session.session_key:
        request.session.create()

    expected = os.getenv("AI_ACCESS_PASSCODE", "").strip()
    if not expected:
        request.session["ai_session_authorized"] = True
        return JsonResponse({"status": "success", "authorized": True})

    try:
        data = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"status": "error", "error": "無效的 JSON 請求格式。"}, status=400)

    provided = str(data.get("passcode") or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        return JsonResponse({"status": "error", "error": "存取驗證碼錯誤。"}, status=403)

    request.session["ai_session_authorized"] = True
    request.session.modified = True
    return JsonResponse({"status": "success", "authorized": True})


@csrf_protect
@require_POST
@require_ai_session
def api_resolve(request):
    """預檢解析使用者自然語言中的股票代號/名稱與任務項目。"""
    try:
        data = json.loads(request.body or "{}")
        query = clean_and_normalize_text(str(data.get("query") or ""))
        if not query:
            return JsonResponse({"status": "error", "error": "請輸入欲分析的任務或股票描述。"}, status=400)

        resolved = resolve_user_intent(query)
        return JsonResponse(resolved)
    except json.JSONDecodeError:
        return JsonResponse({"status": "error", "error": "無效的 JSON 請求格式。"}, status=400)
    except Exception as exc:
        logger.error(f"[AIAnalysisViews] api_resolve 異常: {exc}", exc_info=True)
        return JsonResponse({"status": "error", "error": "任務解析過程發生異常，請稍後再試。"}, status=500)


@csrf_protect
@require_POST
@require_ai_session
def api_analyze(request):
    """
    核心分析入口：
    1. 解析自然語言任務與股票實體（若使用者已點選消歧義候選則優先採用）。
    2. 整合最新股價、新聞情緒、財報、法人籌碼、總經與估值數據。
    3. 調用 Google 最新雲端模型（如 Gemini 4 Hydrogen）進行深度分析並回傳結構化報告。
    """
    try:
        data = json.loads(request.body or "{}")
        query = clean_and_normalize_text(str(data.get("query") or ""))
        selected_symbol = clean_and_normalize_text(str(data.get("selected_symbol") or "")).upper()
        selected_market = clean_and_normalize_text(str(data.get("selected_market") or "")).upper()
        auto_refresh = bool(data.get("auto_refresh", True))

        if not query:
            return JsonResponse({"status": "error", "error": "分析描述不可為空。"}, status=400)

        resolved = resolve_user_intent(query)
        targets = list(resolved.get("targets") or [])
        disambiguation = list(resolved.get("disambiguation") or [])
        tasks = list(resolved.get("tasks") or [])
        timeframe_days = int(resolved.get("timeframe_days") or 30)

        # 若使用者已於消歧義卡片點選明確標的，優先加入為目標
        if selected_symbol and _TICKER_PATTERN.match(selected_symbol):
            from .services.stock_resolver import _lookup_exact_or_fuzzy
            picked = _lookup_exact_or_fuzzy(selected_symbol, market_hint=selected_market)
            if picked:
                targets = [picked[0]]
                disambiguation = []

        if not targets and disambiguation:
            return JsonResponse({
                "status": "needs_confirmation",
                "resolved": resolved,
                "message": "偵測到多筆相近標的，請點選確認您要分析的股票。",
            })

        if not targets:
            return JsonResponse({
                "status": "not_found",
                "resolved": resolved,
                "error": "未能從輸入文字中識別出有效的台股或美股代號與公司名稱，請嘗試輸入股票代號（如 2330 或 NVDA）或完整公司名稱。",
            }, status=404)

        # 單次最多深度分析前 2 檔標的，控制 Token 預算與回應延遲
        analyzed_items = []
        for target in targets[:2]:
            bundle = aggregate_stock_bundle(
                target=target,
                tasks=tasks,
                timeframe_days=timeframe_days,
                auto_refresh=auto_refresh,
            )
            analysis = generate_stock_analysis(
                user_query=query,
                tasks=tasks,
                bundle=bundle,
            )
            analyzed_items.append({
                "target": bundle.get("target"),
                "freshness": bundle.get("freshness"),
                "bundle": bundle,
                "analysis": analysis,
            })

        primary = analyzed_items[0]
        primary_analysis = primary["analysis"]

        # 寫入本機 Session 分析歷史
        hist_record = AiAnalysisHistory.objects.create(
            session_key=request.session.session_key,
            user_query=query[:1000],
            resolved_symbols=[item["target"] for item in analyzed_items],
            tasks=tasks,
            model_used=primary_analysis.get("model_display_name") or primary_analysis.get("model_source") or "",
            usage_summary=primary_analysis.get("usage") or {},
            report_markdown=primary_analysis.get("report_markdown") or "",
            structured_data={
                "headline": primary_analysis.get("headline"),
                "rating": primary_analysis.get("rating"),
                "confidence_score": primary_analysis.get("confidence_score"),
            },
        )

        # 回傳更新後的全域用量儀表數據
        metrics = get_dashboard_metrics()

        return JsonResponse({
            "status": "success",
            "history_id": hist_record.id,
            "resolved": resolved,
            "items": analyzed_items,
            "usage_metrics": metrics,
        })
    except json.JSONDecodeError:
        return JsonResponse({"status": "error", "error": "無效的 JSON 請求格式。"}, status=400)
    except Exception as exc:
        logger.error(f"[AIAnalysisViews] api_analyze 異常: {exc}", exc_info=True)
        return JsonResponse({"status": "error", "error": "AI 分析執行發生內部異常，請稍後再試。"}, status=500)


@require_GET
@require_ai_session
def api_refresh_status(request, ticker):
    """查詢個股背景資料（股價/法人/新聞）更新進度。"""
    clean_ticker = clean_and_normalize_text(ticker).upper()
    if not _TICKER_PATTERN.match(clean_ticker):
        return JsonResponse({"status": "error", "error": "無效的股票代號格式。"}, status=400)

    from stock_Django.data_freshness import get_news_refresh_status, get_refresh_status

    base_sym = clean_ticker.replace(".TWO", "").replace(".TW", "")
    return JsonResponse({
        "status": "success",
        "price_refresh": get_refresh_status(clean_ticker),
        "news_refresh": get_news_refresh_status(base_sym if (".TW" in clean_ticker or clean_ticker.isdigit()) else clean_ticker),
    })


@require_GET
@require_ai_session
def api_usage(request):
    """取得即時全域 AI 用量、配額百分比、7 日趨勢與可用雲端模型清單。"""
    try:
        metrics = get_dashboard_metrics()
        return JsonResponse({"status": "success", "metrics": metrics})
    except Exception as exc:
        logger.error(f"[AIAnalysisViews] api_usage 異常: {exc}", exc_info=True)
        return JsonResponse({"status": "error", "error": "讀取 AI 用量儀表失敗。"}, status=500)


@csrf_protect
@require_POST
@require_ai_session
def api_usage_config(request):
    """更新付費帳戶配額上限設定。"""
    try:
        payload = json.loads(request.body or "{}")
        cfg = update_quota_config(payload)
        metrics = get_dashboard_metrics()
        return JsonResponse({
            "status": "success",
            "config": {
                "tier_name": cfg.tier_name,
                "daily_request_limit": cfg.daily_request_limit,
                "daily_token_limit": cfg.daily_token_limit,
                "rpm_limit": cfg.rpm_limit,
                "tpm_limit": cfg.tpm_limit,
                "daily_budget_usd": float(cfg.daily_budget_usd),
                "warning_pct": cfg.warning_pct,
                "degrade_pct": cfg.degrade_pct,
                "hard_stop_pct": cfg.hard_stop_pct,
            },
            "metrics": metrics,
        })
    except (ValueError, TypeError, json.JSONDecodeError):
        return JsonResponse({"status": "error", "error": "配額參數格式錯誤，請確認數值有效範圍。"}, status=400)
    except Exception as exc:
        logger.error(f"[AIAnalysisViews] api_usage_config 異常: {exc}", exc_info=True)
        return JsonResponse({"status": "error", "error": "儲存配額設定失敗。"}, status=500)


@csrf_protect
@require_POST
@require_ai_session
def api_history_clear(request):
    """清除當前本機 Session 的歷史分析紀錄與暫存參數。"""
    try:
        deleted_count, _ = AiAnalysisHistory.objects.filter(
            session_key=request.session.session_key
        ).delete()
        return JsonResponse({"status": "success", "deleted_count": int(deleted_count)})
    except Exception as exc:
        logger.error(f"[AIAnalysisViews] api_history_clear 異常: {exc}", exc_info=True)
        return JsonResponse({"status": "error", "error": "清除分析紀錄失敗。"}, status=500)
