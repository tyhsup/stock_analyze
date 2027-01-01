# -*- coding: utf-8 -*-
"""
多維度股市即時資料彙整器 (Stock Data Aggregator)
統一整合最新股價技術指標、中英文新聞情緒、財報基本面、三大法人/13F 籌碼、總體經濟與 DCF/相對估值。
"""

import logging
import math
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import text

from .stock_resolver import clean_and_normalize_text

logger = logging.getLogger(__name__)


from stock_Django.http_security import json_safe_value


def _json_safe(val: Any) -> Any:
    """將 Decimal、NumPy 標量/陣列、NaN、Inf、Timestamp 與 datetime 安全轉換為標準 JSON 基本型別。"""
    return json_safe_value(val, round_digits=4)


def _format_commercial_unit(num: Any) -> str:
    """依規範轉換財務數值為常用商業單位 K/M/B/T。"""
    if num is None or num == "N/A":
        return "N/A"
    try:
        val = float(num)
        if math.isnan(val) or math.isinf(val):
            return "N/A"
        abs_v = abs(val)
        if abs_v >= 1e12:
            return f"{val / 1e12:.2f}T"
        if abs_v >= 1e9:
            return f"{val / 1e9:.2f}B"
        if abs_v >= 1e6:
            return f"{val / 1e6:.2f}M"
        if abs_v >= 1e3:
            return f"{val / 1e3:.2f}K"
        return f"{val:,.2f}"
    except (TypeError, ValueError):
        return str(num)


def aggregate_stock_bundle(
    target: Dict[str, Any],
    tasks: Optional[List[str]] = None,
    timeframe_days: int = 30,
    auto_refresh: bool = True,
) -> Dict[str, Any]:
    """
    依據目標股票與任務列表，整合最新股價、新聞、財報、籌碼、估值與總經數據。
    對過期或缺失資料採非同步背景刷新，確保不阻塞 HTTP 請求。
    """
    from stock_Django.services import StockService
    from stock_Django.stock_utils import StockUtils
    from stock_Django.data_freshness import (
        check_news_freshness,
        check_ohlcv_freshness,
        get_news_refresh_status,
        get_refresh_status,
        trigger_news_refresh,
        trigger_refresh_if_stale,
    )

    requested_tasks = set(tasks or ["price", "news", "financials", "chips", "valuation", "macro"])
    symbol = str(target.get("symbol") or "").upper().strip()
    market = str(target.get("market") or ("TW" if symbol.isdigit() else "US")).upper()
    is_tw = market == "TW"

    service = StockService()
    if is_tw:
        valuation_symbol = target.get("valuation_symbol") or f"{symbol}{service._resolve_tw_suffix(symbol)}"
    else:
        valuation_symbol = target.get("valuation_symbol") or symbol

    bundle: Dict[str, Any] = {
        "target": {
            "symbol": symbol,
            "valuation_symbol": valuation_symbol,
            "name": target.get("name") or symbol,
            "market": market,
            "board": target.get("board") or market,
            "industry": target.get("industry") or "",
        },
        "freshness": {
            "price_is_fresh": False,
            "price_last_date": None,
            "news_is_fresh": False,
            "news_last_date": None,
            "refresh_triggered": False,
            "news_refresh_triggered": False,
            "refresh_status": get_refresh_status(valuation_symbol),
            "news_refresh_status": get_news_refresh_status(symbol if is_tw else valuation_symbol),
        },
        "price": {},
        "news": {},
        "financials": {},
        "chips": {},
        "valuation": {},
        "macro": {},
    }

    latest_price: float = 0.0
    table_name = "stock_cost" if is_tw else "stock_cost_us"

    # 1. 檢查資料時效性與非同步刷新（交由 trigger_refresh_if_stale 檢查行情/籌碼/財報暨冷卻鎖）
    try:
        ohlcv_fresh, ohlcv_date = check_ohlcv_freshness(service.sql_op.engine, valuation_symbol, is_tw)
        bundle["freshness"]["price_is_fresh"] = bool(ohlcv_fresh)
        bundle["freshness"]["price_last_date"] = ohlcv_date
        if auto_refresh:
            triggered = trigger_refresh_if_stale(valuation_symbol, is_tw, service.sql_op.engine)
            bundle["freshness"]["refresh_triggered"] = bool(triggered)
    except Exception as exc:
        logger.warning(f"[Aggregator] 檢查股價與財報時效失敗 ({valuation_symbol}): {exc}")

    # 2. 股價與技術指標
    try:
        hist_df, date_df = StockUtils.load_data_c(table_name, valuation_symbol)
        # 若為美股且本地完全無價量，同步快速拉取一次 1 個月快取（保護首次查詢可用）
        if hist_df.empty and not is_tw:
            from agents.mcp_local_db_server import fetch_and_cache_us_stock
            if fetch_and_cache_us_stock(valuation_symbol, period="3mo"):
                hist_df, date_df = StockUtils.load_data_c(table_name, valuation_symbol)

        if not hist_df.empty:
            hist_df = hist_df.copy()
            if date_df is not None and not date_df.empty and "Date" in date_df.columns and len(date_df) == len(hist_df):
                hist_df.index = pd.to_datetime(date_df["Date"]).dt.normalize()
            hist_df = hist_df.sort_index()
            latest_row = hist_df.iloc[-1]
            latest_price = float(latest_row["Close"])
            prev_close = float(hist_df["Close"].iloc[-2]) if len(hist_df) >= 2 else latest_price
            close_5d = float(hist_df["Close"].iloc[-6]) if len(hist_df) >= 6 else latest_price
            close_20d = float(hist_df["Close"].iloc[-21]) if len(hist_df) >= 21 else latest_price

            pct_1d = ((latest_price - prev_close) / prev_close * 100.0) if prev_close else 0.0
            pct_5d = ((latest_price - close_5d) / close_5d * 100.0) if close_5d else 0.0
            pct_20d = ((latest_price - close_20d) / close_20d * 100.0) if close_20d else 0.0

            ma_features = {}
            try:
                from stock_Django.dataset_builders import MovingAverageTrendExtractor
                ma_features = MovingAverageTrendExtractor.extract_ma_features(hist_df)
            except Exception as exc_ma:
                logger.warning(f"[Aggregator] MA 特徵計算失敗: {exc_ma}")

            window = max(10, min(int(timeframe_days or 30), 90))
            tail_df = hist_df.tail(window)
            series = [
                {
                    "date": idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10],
                    "open": round(float(r["Open"]), 2),
                    "high": round(float(r["High"]), 2),
                    "low": round(float(r["Low"]), 2),
                    "close": round(float(r["Close"]), 2),
                    "volume": int(r["Volume"]) if pd.notna(r["Volume"]) else 0,
                }
                for idx, r in tail_df.iterrows()
            ]
            last_dt = series[-1]["date"] if series else None
            bundle["freshness"]["price_last_date"] = bundle["freshness"]["price_last_date"] or last_dt

            bundle["price"] = {
                "latest_date": last_dt,
                "close": round(latest_price, 2),
                "open": round(float(latest_row["Open"]), 2),
                "high": round(float(latest_row["High"]), 2),
                "low": round(float(latest_row["Low"]), 2),
                "volume": int(latest_row["Volume"]) if pd.notna(latest_row["Volume"]) else 0,
                "pct_change_1d": round(pct_1d, 2),
                "pct_change_5d": round(pct_5d, 2),
                "pct_change_20d": round(pct_20d, 2),
                "ma_alignment": ma_features.get("ma_alignment", "N/A"),
                "bias_20": ma_features.get("bias_20", "N/A"),
                "volume_confirmation": ma_features.get("volume_confirmation", "N/A"),
                "rsi": (ma_features.get("rsi_analysis") or {}),
                "macd": (ma_features.get("macd_analysis") or {}),
                "bollinger": (ma_features.get("bollinger_analysis") or {}),
                "recent_signals": ma_features.get("recent_signals", []),
                "series": series,
            }
    except Exception as exc:
        logger.warning(f"[Aggregator] 股價載入失敗 ({valuation_symbol}): {exc}")

    # 3. 最新新聞與情緒
    if "news" in requested_tasks or True:
        try:
            from stock_Django.news_excel import NewsExcelManager
            from stock_Django.agent_news_analyzer import sanitize_for_prompt

            news_mgr = NewsExcelManager()
            news_key_ticker = symbol if is_tw else valuation_symbol
            news_fresh = check_news_freshness(news_key_ticker)
            bundle["freshness"]["news_is_fresh"] = bool(news_fresh)
            bundle["freshness"]["news_last_date"] = news_mgr.get_latest_date(news_key_ticker)

            if auto_refresh and "news" in requested_tasks and not news_fresh:
                en_cnt = 0 if is_tw else 15
                triggered_n = trigger_news_refresh(news_key_ticker, limit=25, en_limit=en_cnt)
                bundle["freshness"]["news_refresh_triggered"] = bool(triggered_n)

            raw_news = news_mgr.read_news(news_key_ticker, limit=20)
            if not raw_news and valuation_symbol != news_key_ticker:
                raw_news = news_mgr.read_news(valuation_symbol, limit=20)

            pos = sum(1 for n in raw_news if n.get("正負分析") == "正面")
            neg = sum(1 for n in raw_news if n.get("正負分析") == "負面")
            neu = max(0, len(raw_news) - pos - neg)
            score = round((pos + 0.5 * neu) / len(raw_news) * 100.0, 1) if raw_news else 50.0
            label = "正面" if pos > neg else ("負面" if neg > pos else "中性")

            items = []
            for n in raw_news[:10]:
                raw_link = str(n.get("連結") or "").strip()
                safe_link = raw_link if raw_link.startswith(("https://", "http://")) else ""
                items.append({
                    "title": clean_and_normalize_text(str(n.get("標題") or ""))[:140],
                    "date": str(n.get("日期") or ""),
                    "source": clean_and_normalize_text(str(n.get("來源") or "")),
                    "sentiment": str(n.get("正負分析") or "中立"),
                    "confidence": str(n.get("信心度") or ""),
                    "impact_scope": str(n.get("影響範疇") or ""),
                    "summary": sanitize_for_prompt(str(n.get("分析摘要") or n.get("內容") or ""), max_chars=220),
                    "link": safe_link,
                })

            bundle["news"] = {
                "total": len(raw_news),
                "positive": pos,
                "negative": neg,
                "neutral": neu,
                "sentiment_label": label,
                "sentiment_score": score,
                "items": items,
            }
        except Exception as exc:
            logger.warning(f"[Aggregator] 新聞讀取失敗 ({valuation_symbol}): {exc}")

    # 4. 財報與基本面
    if "financials" in requested_tasks or "valuation" in requested_tasks or True:
        try:
            from stock_Django.fundamental_collector import FundamentalDataCollector
            from agents.mcp_local_db_server import query_earnings_data

            fundamentals = FundamentalDataCollector.collect_fundamentals(
                ticker=symbol,
                valuation_symbol=valuation_symbol,
                is_tw=is_tw,
                latest_price=latest_price,
                service=service,
            )
            earnings = query_earnings_data(symbol if is_tw else valuation_symbol, limit_quarters=6)
            quarters_fmt = []
            for q in (earnings.get("data") or []):
                items_fmt = {k: _format_commercial_unit(v) for k, v in list((q.get("items") or {}).items())[:18]}
                quarters_fmt.append({
                    "year": q.get("year"),
                    "quarter": q.get("quarter"),
                    "items": items_fmt,
                })

            bundle["financials"] = {
                "metrics": _json_safe(fundamentals),
                "quarterly_raw": quarters_fmt,
            }
        except Exception as exc:
            logger.warning(f"[Aggregator] 財報蒐集失敗 ({valuation_symbol}): {exc}")

    # 5. 法人籌碼面
    if "chips" in requested_tasks or True:
        try:
            from agents.mcp_local_db_server import query_taiwan_chips, query_us_market_data

            if is_tw:
                chips_res = query_taiwan_chips(symbol, limit=10)
                rows = chips_res.get("data") or []
                foreign_5d = sum(int(r.get("foreign_net") or 0) for r in rows[:5])
                trust_5d = sum(int(r.get("trust_net") or 0) for r in rows[:5])
                dealer_5d = sum(int(r.get("dealer_net") or 0) for r in rows[:5])
                total_5d = sum(int(r.get("total_net") or 0) for r in rows[:5])
                bundle["chips"] = {
                    "market": "TW",
                    "summary": {
                        "foreign_net_5d": foreign_5d,
                        "trust_net_5d": trust_5d,
                        "dealer_net_5d": dealer_5d,
                        "total_net_5d": total_5d,
                    },
                    "recent_rows": _json_safe(rows[:10]),
                }
            else:
                us_res = query_us_market_data(valuation_symbol, limit=10)
                bundle["chips"] = {
                    "market": "US",
                    "holders": _json_safe(us_res.get("holders") or []),
                }
        except Exception as exc:
            logger.warning(f"[Aggregator] 籌碼讀取失敗 ({valuation_symbol}): {exc}")

    # 6. 合理估值 (ValuationService)
    if "valuation" in requested_tasks or True:
        try:
            from valuation.services.valuation_service import ValuationService

            val_res = ValuationService.calculate_valuation(valuation_symbol)
            if isinstance(val_res, dict) and "error" not in val_res:
                is_etf_res = bool(val_res.get("is_etf"))
                if is_etf_res:
                    etf_cur = val_res.get("current_price")
                    etf_nav = val_res.get("nav_price")
                    etf_upside = None
                    if etf_cur and etf_nav and float(etf_cur) > 0:
                        etf_upside = round((float(etf_nav) / float(etf_cur)) - 1.0, 4)
                    bundle["valuation"] = _json_safe({
                        "is_etf": True,
                        "currency": val_res.get("currency", "TWD" if is_tw else "USD"),
                        "current_price": etf_cur,
                        "fair_value": etf_nav,
                        "nav_price": etf_nav,
                        "discount_premium_pct": val_res.get("discount_premium_pct"),
                        "dividend_yield": val_res.get("dividend_yield"),
                        "nav_status": val_res.get("nav_status", ""),
                        "dcf_value": None,
                        "pe_value": None,
                        "pb_value": None,
                        "graham_value": None,
                        "ev_ebitda_value": None,
                        "upside": etf_upside,
                        "wacc": None,
                        "terminal_growth": None,
                        "is_flagged": False,
                        "flag_reason": "",
                    })
                else:
                    dcf_block = val_res.get("dcf") or {}
                    mkt_block = val_res.get("market_approach") or {}
                    assump_block = val_res.get("assumptions") or {}
                    flag_reasons = val_res.get("flag_reasons") or []
                    flag_reason_str = val_res.get("flag_reason") or (
                        "；".join(str(x) for x in flag_reasons if x) if isinstance(flag_reasons, list) else ""
                    )
                    bundle["valuation"] = _json_safe({
                        "is_etf": False,
                        "currency": val_res.get("currency", "TWD" if is_tw else "USD"),
                        "current_price": val_res.get("current_price"),
                        "fair_value": val_res.get("fair_value") if val_res.get("fair_value") is not None else val_res.get("blended_value"),
                        "dcf_value": dcf_block.get("implied_price") if isinstance(dcf_block, dict) else (val_res.get("dcf_value") or val_res.get("dcf_per_share")),
                        "pe_value": mkt_block.get("pe_price") if isinstance(mkt_block, dict) else val_res.get("pe_value"),
                        "pb_value": mkt_block.get("pb_price") if isinstance(mkt_block, dict) else val_res.get("pb_value"),
                        "ev_ebitda_value": mkt_block.get("ev_ebitda_price") if isinstance(mkt_block, dict) else None,
                        "graham_value": val_res.get("graham_value"),
                        "upside": val_res.get("upside"),
                        "wacc": dcf_block.get("wacc") if (isinstance(dcf_block, dict) and dcf_block.get("wacc") is not None) else assump_block.get("wacc"),
                        "terminal_growth": assump_block.get("exit_growth_rate") if isinstance(assump_block, dict) else val_res.get("terminal_growth"),
                        "is_flagged": bool(val_res.get("is_flagged")),
                        "flag_reason": flag_reason_str,
                    })
            else:
                bundle["valuation"] = {"error": (val_res or {}).get("error", "估值資料不足")}
        except Exception as exc:
            logger.warning(f"[Aggregator] 估值計算失敗 ({valuation_symbol}): {exc}")
            bundle["valuation"] = {"error": "估值模組暫無足夠歷史財報"}

    # 7. 總體經濟與產業資訊
    try:
        from market_data.models import MacroTW, MacroUS

        macro_latest: Dict[str, Any] = {}
        if is_tw:
            with service.sql_op.engine.connect() as conn:
                row_ind = conn.execute(
                    text("SELECT 產業別 FROM stock_table_tw WHERE 有價證卷代號 = :sym"),
                    {"sym": symbol},
                ).fetchone()
                if row_ind and row_ind[0]:
                    bundle["target"]["industry"] = str(row_ind[0]).strip()
            for m in ("M1B_YOY", "M2_YOY", "CPI_YOY", "TW_DISCOUNT_RATE", "TW_GDP_YOY", "TW_UNRATE"):
                obj = MacroTW.objects.filter(metric=m).order_by("-date").first()
                if obj and obj.value is not None:
                    macro_latest[m] = {"date": obj.date.strftime("%Y-%m-%d"), "value": float(obj.value)}
        else:
            with service.sql_op.engine.connect() as conn:
                row_ind = conn.execute(
                    text("SELECT sector, industry FROM stock_metadata WHERE symbol = :sym"),
                    {"sym": valuation_symbol},
                ).fetchone()
                if row_ind and row_ind[0]:
                    bundle["target"]["industry"] = " / ".join([str(x).strip() for x in row_ind if x])
            for m in ("FEDFUNDS", "US_YIELD_SPREAD", "US_CREDIT_SPREAD", "US_CORE_PCE_YOY"):
                obj = MacroUS.objects.filter(metric=m).order_by("-date").first()
                if obj and obj.value is not None:
                    macro_latest[m] = {"date": obj.date.strftime("%Y-%m-%d"), "value": float(obj.value)}
        bundle["macro"] = macro_latest
    except Exception as exc:
        logger.warning(f"[Aggregator] 總經資料載入失敗: {exc}")

    return _json_safe(bundle)
