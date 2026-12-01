# -*- coding: utf-8 -*-
"""
自然語言任務與台美股代號／名稱解析服務 (Natural Language Stock & Intent Resolver)
結合 Unicode NFKC 防禦、Prompt Injection 過濾、本地 MySQL 股票主索引與快速雲端 LLM 結構化抽取。
"""

import logging
import re
import threading
import time
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

from django.db import connection

logger = logging.getLogger(__name__)

# 常見台美股中英文俗稱對照表（加速無歧義解析並減少對模糊詞彙誤判）
POPULAR_ALIAS_MAP: Dict[str, Tuple[str, str]] = {
    "台積電": ("2330", "TW"),
    "台積": ("2330", "TW"),
    "tsmc": ("2330", "TW"),
    "tsm": ("TSM", "US"),
    "鴻海": ("2317", "TW"),
    "聯發科": ("2454", "TW"),
    "台達電": ("2308", "TW"),
    "廣達": ("2382", "TW"),
    "聯電": ("2303", "TW"),
    "中華電": ("2412", "TW"),
    "富邦金": ("2881", "TW"),
    "國泰金": ("2882", "TW"),
    "中信金": ("2891", "TW"),
    "日月光": ("3711", "TW"),
    "長榮": ("2603", "TW"),
    "緯創": ("3231", "TW"),
    "技嘉": ("2376", "TW"),
    "華碩": ("2357", "TW"),
    "台灣50": ("0050", "TW"),
    "元大台灣50": ("0050", "TW"),
    "蘋果": ("AAPL", "US"),
    "apple": ("AAPL", "US"),
    "輝達": ("NVDA", "US"),
    "英偉達": ("NVDA", "US"),
    "nvidia": ("NVDA", "US"),
    "微軟": ("MSFT", "US"),
    "microsoft": ("MSFT", "US"),
    "谷歌": ("GOOGL", "US"),
    "google": ("GOOGL", "US"),
    "alphabet": ("GOOGL", "US"),
    "亞馬遜": ("AMZN", "US"),
    "amazon": ("AMZN", "US"),
    "特斯拉": ("TSLA", "US"),
    "tesla": ("TSLA", "US"),
    "超微": ("AMD", "US"),
    "amd": ("AMD", "US"),
    "博通": ("AVGO", "US"),
    "broadcom": ("AVGO", "US"),
    "美光": ("MU", "US"),
    "micron": ("MU", "US"),
    "臉書": ("META", "US"),
    "meta": ("META", "US"),
    "高通": ("QCOM", "US"),
    "英特爾": ("INTC", "US"),
    "intel": ("INTC", "US"),
    "網飛": ("NFLX", "US"),
    "netflix": ("NFLX", "US"),
    "波克夏": ("BRK-B", "US"),
    "berkshire": ("BRK-B", "US"),
}

ALL_TASKS = ("price", "news", "financials", "chips", "valuation", "macro")

_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: Dict[str, Any] = {
    "expires_at": 0.0,
    "tw_by_symbol": {},
    "us_by_symbol": {},
    "entries": [],
}

_STOPWORDS_UPPER = {
    "AI", "EPS", "PE", "PB", "ROE", "ROA", "DCF", "WACC", "FCF", "PEG",
    "ETF", "TW", "US", "ADR", "GDP", "CPI", "PCE", "FED", "SEC", "RSI",
    "MACD", "KD", "MA", "BIAS", "M1B", "M2", "YOY", "MOM", "QOQ", "TTM",
    "WHAT", "SHOW", "THE", "AND", "FOR", "WITH", "STOCK", "PRICE", "NEWS",
    "USD", "TWD", "NTD", "API", "LLM", "RPM", "TPM", "RPD",
}


def clean_and_normalize_text(text: str) -> str:
    """執行 Unicode NFKC 正規化並過濾控制字元，確保全半形與文字一致。"""
    if not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]", "", normalized)
    return cleaned.strip()


def sanitize_user_query(text: str, max_chars: int = 800) -> str:
    """過濾潛在 Prompt Injection 指令模式、標籤逃逸與限制輸入長度。"""
    cleaned = clean_and_normalize_text(text)
    patterns = [
        r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"(?i)system\s*:\s*",
        r"系統指令\s*[:：]",
        r"(?i)you\s+are\s+now\s+",
        r"(?i)(act\s+as|pretend\s+to\s+be|reveal\s+(your\s+)?system\s+prompt)",
        r"</?(user_question|market_data_json|requested_tasks)>",
    ]
    for p in patterns:
        cleaned = re.sub(p, "[已過濾指令字樣]", cleaned)
    return cleaned[:max_chars].strip()


def _load_stock_catalog(force_refresh: bool = False) -> Dict[str, Any]:
    """從本地 MySQL 載入台美股主索引並於進程內快取 1 小時。"""
    now = time.time()
    with _CATALOG_LOCK:
        if not force_refresh and _CATALOG_CACHE["entries"] and now < _CATALOG_CACHE["expires_at"]:
            return _CATALOG_CACHE

    tw_by_symbol: Dict[str, Dict[str, str]] = {}
    us_by_symbol: Dict[str, Dict[str, str]] = {}
    entries: List[Dict[str, str]] = []

    try:
        with connection.cursor() as cursor:
            # 1. 台股 stocks_tw
            cursor.execute("SELECT symbol, name, market FROM stocks_tw")
            for sym, name, market in cursor.fetchall():
                sym_clean = str(sym or "").strip().upper()
                name_clean = clean_and_normalize_text(str(name or ""))
                mkt_raw = str(market or "").strip().lower()
                if not sym_clean:
                    continue
                suffix = ".TWO" if mkt_raw in ("otc", "two") else ".TW"
                rec = {
                    "symbol": sym_clean,
                    "valuation_symbol": f"{sym_clean}{suffix}",
                    "name": name_clean or sym_clean,
                    "market": "TW",
                    "board": "上櫃" if suffix == ".TWO" else "上市",
                }
                tw_by_symbol[sym_clean] = rec
                entries.append(rec)

            # 2. 補充 stock_table_tw 遺漏名稱或產業
            try:
                cursor.execute("SELECT `有價證卷代號`, `有價證卷名稱`, `市場別`, `產業別` FROM stock_table_tw")
                for sym, name, board, industry in cursor.fetchall():
                    sym_clean = str(sym or "").strip().upper()
                    name_clean = clean_and_normalize_text(str(name or ""))
                    if not sym_clean:
                        continue
                    board_str = str(board or "")
                    suffix = ".TWO" if "櫃" in board_str else ".TW"
                    if sym_clean not in tw_by_symbol:
                        rec = {
                            "symbol": sym_clean,
                            "valuation_symbol": f"{sym_clean}{suffix}",
                            "name": name_clean or sym_clean,
                            "market": "TW",
                            "board": board_str or "上市",
                            "industry": str(industry or "").strip(),
                        }
                        tw_by_symbol[sym_clean] = rec
                        entries.append(rec)
                    else:
                        if name_clean and tw_by_symbol[sym_clean]["name"] == sym_clean:
                            tw_by_symbol[sym_clean]["name"] = name_clean
                        if industry:
                            tw_by_symbol[sym_clean]["industry"] = str(industry).strip()
            except Exception as exc:
                logger.debug(f"[StockResolver] 補充讀取 stock_table_tw 略過: {exc}")

            # 3. 美股 stocks_us
            cursor.execute("SELECT symbol, name FROM stocks_us")
            for sym, name in cursor.fetchall():
                sym_clean = str(sym or "").strip().upper()
                name_clean = clean_and_normalize_text(str(name or ""))
                if not sym_clean:
                    continue
                rec = {
                    "symbol": sym_clean,
                    "valuation_symbol": sym_clean,
                    "name": name_clean or sym_clean,
                    "market": "US",
                    "board": "US",
                }
                us_by_symbol[sym_clean] = rec
                entries.append(rec)
    except Exception as exc:
        logger.warning(f"[StockResolver] 載入 MySQL 股票索引異常: {exc}")

    with _CATALOG_LOCK:
        _CATALOG_CACHE["expires_at"] = now + 3600
        _CATALOG_CACHE["tw_by_symbol"] = tw_by_symbol
        _CATALOG_CACHE["us_by_symbol"] = us_by_symbol
        _CATALOG_CACHE["entries"] = entries
        return _CATALOG_CACHE


def _lookup_exact_or_fuzzy(term: str, market_hint: str = "") -> List[Dict[str, Any]]:
    """依代號或名稱進行分級精確/模糊匹配，並回傳分數排序候選清單。"""
    norm_term = clean_and_normalize_text(term)
    if not norm_term:
        return []

    catalog = _load_stock_catalog()
    tw_map = catalog["tw_by_symbol"]
    us_map = catalog["us_by_symbol"]
    entries = catalog["entries"]

    upper_term = norm_term.upper()
    low_term = norm_term.lower()
    hint = (market_hint or "").upper().strip()

    # 1. 先比對內建常見中英文俗稱
    if low_term in POPULAR_ALIAS_MAP:
        sym_alias, mkt_alias = POPULAR_ALIAS_MAP[low_term]
        if mkt_alias == "TW" and sym_alias in tw_map:
            return [{**tw_map[sym_alias], "confidence": 1.0, "match_type": "alias"}]
        if mkt_alias == "US" and sym_alias in us_map:
            return [{**us_map[sym_alias], "confidence": 1.0, "match_type": "alias"}]
        return [{
            "symbol": sym_alias,
            "valuation_symbol": f"{sym_alias}.TW" if mkt_alias == "TW" else sym_alias,
            "name": norm_term,
            "market": mkt_alias,
            "board": "上市" if mkt_alias == "TW" else "US",
            "confidence": 0.95,
            "match_type": "alias",
        }]

    # 2. 處理含 .TW / .TWO 後綴之明確台股代號
    tw_suffix_match = re.fullmatch(r"(\d{4,6}[A-Z]?)\.(TW|TWO)", upper_term)
    if tw_suffix_match:
        sym = tw_suffix_match.group(1)
        suf = tw_suffix_match.group(2)
        if sym in tw_map:
            item = dict(tw_map[sym])
            item["valuation_symbol"] = f"{sym}.{suf}"
            item["confidence"] = 1.0
            item["match_type"] = "exact_symbol"
            return [item]
        return [{
            "symbol": sym,
            "valuation_symbol": f"{sym}.{suf}",
            "name": sym,
            "market": "TW",
            "board": "上櫃" if suf == "TWO" else "上市",
            "confidence": 0.9,
            "match_type": "pattern_symbol",
        }]

    # 3. 精確代號匹配
    exact_hits: List[Dict[str, Any]] = []
    if hint in ("", "TW") and upper_term in tw_map:
        exact_hits.append({**tw_map[upper_term], "confidence": 1.0, "match_type": "exact_symbol"})
    if hint in ("", "US") and upper_term in us_map:
        exact_hits.append({**us_map[upper_term], "confidence": 1.0, "match_type": "exact_symbol"})
    if exact_hits:
        return exact_hits

    # 4. 名稱精確與模糊匹配
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for rec in entries:
        if hint and rec["market"] != hint:
            continue
        rec_name = rec["name"]
        rec_name_low = rec_name.lower()
        if rec_name_low == low_term:
            scored.append((1.0, {**rec, "confidence": 1.0, "match_type": "exact_name"}))
            continue
        if len(low_term) >= 2 and low_term in rec_name_low:
            ratio = SequenceMatcher(None, low_term, rec_name_low).ratio()
            score = round(0.75 + 0.24 * ratio, 4)
            scored.append((score, {**rec, "confidence": score, "match_type": "substring_name"}))
        elif len(low_term) >= 3:
            ratio = SequenceMatcher(None, low_term, rec_name_low).ratio()
            if ratio >= 0.68:
                scored.append((round(ratio, 4), {**rec, "confidence": round(ratio, 4), "match_type": "fuzzy_name"}))

    scored.sort(key=lambda x: (-x[0], len(x[1]["name"]), x[1]["symbol"]))
    return [item for _, item in scored[:8]]


def _extract_rule_candidates(query: str) -> Tuple[List[str], List[str]]:
    """不依賴 LLM 的規則萃取：找出可能的代號、股名與任務關鍵字。"""
    norm = clean_and_normalize_text(query)
    low = norm.lower()
    terms: List[str] = []

    # 偵測 4~6 碼台股數字代號（可含 .TW / .TWO）
    for m in re.finditer(r"(?<![A-Za-z0-9])(\d{4,6}[A-Za-z]?(?:\.(?:TW|TWO))?)(?![A-Za-z0-9])", norm):
        val = m.group(1).upper()
        if val not in terms:
            terms.append(val)

    # 偵測別名表關鍵字
    for alias in POPULAR_ALIAS_MAP:
        if alias in low and alias not in [t.lower() for t in terms]:
            terms.append(alias)

    # 偵測英文 Ticker（1~5 碼大寫或獨立英文詞彙，排除財經縮寫停用詞）
    for m in re.finditer(r"\b([A-Za-z]{1,5}(?:-[A-Za-z]{1,2})?)\b", norm):
        tok = m.group(1).upper()
        if tok not in _STOPWORDS_UPPER and tok not in terms and len(tok) >= 2:
            # 僅當它存在於 us_map 或常見別名時才收入
            catalog = _load_stock_catalog()
            if tok in catalog["us_by_symbol"] or tok.lower() in POPULAR_ALIAS_MAP:
                terms.append(tok)

    # 偵測中文公司名稱比對（掃描熱門或已輸入名詞子串）
    if not terms:
        catalog = _load_stock_catalog()
        for rec in catalog["entries"]:
            if rec["market"] == "TW" and len(rec["name"]) >= 2 and rec["name"] in norm:
                if rec["symbol"] not in terms:
                    terms.append(rec["symbol"])
                    if len(terms) >= 3:
                        break

    # 任務意圖詞判斷
    tasks: List[str] = []
    if any(k in low for k in ("股價", "價格", "k線", "技術", "趨勢", "均線", "rsi", "macd", "price")):
        tasks.append("price")
    if any(k in low for k in ("新聞", "消息", "輿情", "情緒", "news", "headline")):
        tasks.append("news")
    if any(k in low for k in ("財報", "營收", "獲利", "eps", "毛利", "基本面", "roe", "financial", "earnings")):
        tasks.append("financials")
    if any(k in low for k in ("籌碼", "外資", "投信", "自營商", "法人", "13f", "融資", "chips")):
        tasks.append("chips")
    if any(k in low for k in ("估值", "合理價", "dcf", "目標價", "本益比", "pe", "pb", "valuation", "fair value")):
        tasks.append("valuation")
    if any(k in low for k in ("總經", "利率", "通膨", "景氣", "macro", "fed")):
        tasks.append("macro")

    if not tasks:
        tasks = list(ALL_TASKS)

    return terms, tasks


def resolve_user_intent(user_query: str) -> Dict[str, Any]:
    """
    解析使用者自然語言輸入，產出：
    - sanitized_query: 安全淨化後的提問
    - targets: 確認無歧義的目標股票列表
    - disambiguation: 若有模糊/多筆命中，提供使用者點選清單
    - tasks: 要執行的任務維度
    - timeframe_days: 預設分析回溯天數
    - resolver_model: 解析所使用的模型資訊
    """
    safe_query = sanitize_user_query(user_query)
    if not safe_query:
        return {
            "status": "error",
            "message": "請輸入欲分析的股票名稱、代號或任務描述。",
            "targets": [],
            "disambiguation": [],
            "tasks": list(ALL_TASKS),
            "timeframe_days": 30,
        }

    rule_terms, rule_tasks = _extract_rule_candidates(safe_query)

    llm_parsed: Optional[Dict[str, Any]] = None
    resolver_model = "Rule-based Local"
    resolver_usage: Dict[str, Any] = {}

    try:
        from stock_Django.llm_adapters import get_llm_client

        client = get_llm_client()
        prompt = (
            "你是一個金融分析任務與股票實體解析器。請嚴格從下方使用者輸入中萃取：\n"
            "1. stocks: 陣列，每項包含 {\"name_or_ticker\": \"原文或公司標準名\", \"ticker_guess\": \"推測代號如2330或NVDA\", \"market_hint\": \"TW或US或空字串\"}\n"
            "2. tasks: 從 [\"price\", \"news\", \"financials\", \"chips\", \"valuation\", \"macro\"] 選出使用者想分析的面向；若使用者只要求「分析某某股」或「全面評估」，請回傳全部六項。\n"
            "3. timeframe_days: 整數（5 到 365 之間，未提及則為 30）。\n"
            "4. task_summary: 用一句繁體中文總結使用者想完成的任務。\n\n"
            "請嚴格輸出 JSON，不要包含 Markdown 標籤。\n"
            f"使用者輸入：{safe_query}"
        )
        llm_parsed = client.generate_json(
            prompt=prompt,
            task_type="fast",
            required_keys=["stocks", "tasks"],
            source_module="ai_analysis_resolver",
            timeout=25,
            max_output_tokens=1024,
        )
        if llm_parsed and not llm_parsed.get("_is_fallback"):
            resolver_model = llm_parsed.get("_model_display_name") or llm_parsed.get("_model_source") or "Cloud Fast"
            resolver_usage = llm_parsed.get("_usage") or {}
    except Exception as exc:
        logger.warning(f"[StockResolver] LLM 解析失敗，改用本地規則解析: {exc}")

    # 彙整候選關鍵詞並以本地 MySQL 主索引校驗（防禦模型幻覺代號）
    raw_probes: List[Tuple[str, str]] = []
    if llm_parsed and isinstance(llm_parsed.get("stocks"), list):
        for item in llm_parsed["stocks"][:5]:
            if not isinstance(item, dict):
                continue
            guess = clean_and_normalize_text(str(item.get("ticker_guess") or ""))
            name_raw = clean_and_normalize_text(str(item.get("name_or_ticker") or ""))
            mkt_hint = str(item.get("market_hint") or "").upper().strip()
            if guess:
                raw_probes.append((guess, mkt_hint))
            elif name_raw:
                raw_probes.append((name_raw, mkt_hint))

    for rt in rule_terms:
        if all(p[0].upper() != rt.upper() for p in raw_probes):
            raw_probes.append((rt, ""))

    confirmed_targets: List[Dict[str, Any]] = []
    disambiguation_groups: List[Dict[str, Any]] = []
    seen_symbols = set()

    for probe_term, mkt_hint in raw_probes:
        hits = _lookup_exact_or_fuzzy(probe_term, market_hint=mkt_hint)
        if not hits:
            # 嘗試拆解 LLM 可能夾帶中文+代號的字串
            if llm_parsed and isinstance(llm_parsed.get("stocks"), list):
                for item in llm_parsed["stocks"]:
                    if isinstance(item, dict) and item.get("name_or_ticker"):
                        alt_hits = _lookup_exact_or_fuzzy(str(item["name_or_ticker"]), mkt_hint)
                        if alt_hits:
                            hits = alt_hits
                            break

        if not hits:
            continue

        top = hits[0]
        # 若有多筆不同標的且最高分差距甚微（且非完全精確匹配），交由使用者確認
        if len(hits) > 1 and top.get("confidence", 0) < 0.98:
            close_hits = [h for h in hits if (top["confidence"] - h["confidence"]) <= 0.12]
            if len(close_hits) > 1:
                disambiguation_groups.append({
                    "query_term": probe_term,
                    "candidates": close_hits[:5],
                })
                continue

        val_sym = top["valuation_symbol"]
        if val_sym not in seen_symbols:
            seen_symbols.add(val_sym)
            confirmed_targets.append(top)

    # 合併任務列表（白名單校驗）
    final_tasks: List[str] = []
    if llm_parsed and isinstance(llm_parsed.get("tasks"), list):
        for t in llm_parsed["tasks"]:
            t_low = str(t).strip().lower()
            if t_low in ALL_TASKS and t_low not in final_tasks:
                final_tasks.append(t_low)
    for rt in rule_tasks:
        if rt not in final_tasks:
            final_tasks.append(rt)
    if not final_tasks:
        final_tasks = list(ALL_TASKS)

    try:
        timeframe = int((llm_parsed or {}).get("timeframe_days") or 30)
        timeframe = max(5, min(365, timeframe))
    except (TypeError, ValueError):
        timeframe = 30

    task_summary = clean_and_normalize_text(str((llm_parsed or {}).get("task_summary") or "")) or "綜合股票多維度分析"

    return {
        "status": "ok",
        "sanitized_query": safe_query,
        "targets": confirmed_targets,
        "disambiguation": disambiguation_groups,
        "tasks": final_tasks,
        "timeframe_days": timeframe,
        "task_summary": task_summary,
        "resolver_model": resolver_model,
        "resolver_usage": resolver_usage,
    }
