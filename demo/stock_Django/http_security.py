# -*- coding: utf-8 -*-
"""
共用資訊安全、TLS 憑證驗證、SSRF 防護與金融數值防禦工具模組 (http_security.py)。

職責：
1. 提供強制 TLS 憑證驗證 (certifi) 與網域白名單 SSRF 防護之 Session / HTTP 呼叫器。
2. 提供股票代號正則白名單驗證、錯誤日誌脫敏與 Prompt Injection 文字淨化。
3. 提供 yfinance 殖利率百分比正規化 (防範 100 倍溢位) 與 JSON 安全型別轉換。
"""

import ipaddress
import logging
import math
import re
import socket
import unicodedata
from datetime import date, datetime
from decimal import Decimal
from typing import Any, FrozenSet, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlparse

import certifi
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

# 嚴格允許對外連線之官方／金融資料來源 HTTPS 主機白名單 (SSRF 防護)
ALLOWED_EXTERNAL_HOSTS: FrozenSet[str] = frozenset({
    "openapi.twse.com.tw",
    "www.twse.com.tw",
    "isin.twse.com.tw",
    "mops.twse.com.tw",
    "mopsov.twse.com.tw",
    "www.tpex.org.tw",
    "smart.tdcc.com.tw",
    "cpx.cbc.gov.tw",
    "nstatdb.dgbas.gov.tw",
    "www.stat.gov.tw",
    "histock.tw",
    "fubon-ebrokerdj.fbs.com.tw",
    "jdata.yuanta.com.tw",
    "5850web.moneydj.com",
    "data.sec.gov",
    "www.sec.gov",
    "efts.sec.gov",
    "query1.finance.yahoo.com",
    "query2.finance.yahoo.com",
    "fc.yahoo.com",
    "feeds.finance.yahoo.com",
    "finance.yahoo.com",
    "guce.yahoo.com",
    "stockzoa.com",
    "www.stockzoa.com",
    "fred.stlouisfed.org",
    "news.cnyes.com",
    "api.cnyes.com",
    "www.cnbc.com",
    "search.cnbc.com",
    "quote.cnbc.com",
    "www.macrotrends.net",
    "www.ptt.cc",
})

_TICKER_RE = re.compile(r"^[A-Z0-9.\-]{1,20}$")
_INJECTION_PATTERNS = (
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    re.compile(r"(?i)system\s*:\s*"),
    re.compile(r"系統指令\s*[:：]"),
    re.compile(r"(?i)you\s+are\s+now\s+"),
    re.compile(r"(?i)(act\s+as|pretend\s+to\s+be|reveal\s+(your\s+)?system\s+prompt)"),
    re.compile(r"</?(user_question|market_data_json|requested_tasks|system|assistant)>", re.IGNORECASE),
)

DEFAULT_HTTP_TIMEOUT: Tuple[int, int] = (5, 20)
DEFAULT_MAX_RESPONSE_BYTES: int = 20 * 1024 * 1024  # 20 MB 防記憶體耗盡上限
YFINANCE_429_COOLDOWN_KEY: str = "lock:cooldown:yfinance_429"
YFINANCE_429_DEFAULT_TTL: int = 300


class UnsafeURLError(ValueError):
    """對外 URL 未通過協定、內網 IP 阻斷或網域白名單驗證時拋出之例外。"""


def get_tls_ca_bundle() -> str:
    """
    取得系統與 Mozilla 認證之 CA 憑證束路徑。

    回傳：
        certifi 憑證束檔案路徑字串。
    """
    return certifi.where()


def _is_forbidden_ip(ip_str: str) -> bool:
    """檢查 IP 是否屬於私網、迴路、保留、鏈路本地或未指定位址。"""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_external_url(
    url: str,
    allowed_hosts: Optional[Iterable[str]] = None,
    allow_http: bool = False,
    resolve_dns: bool = False,
) -> str:
    """
    驗證外部 URL 是否合法且符合 SSRF 安全白名單。

    參數：
        url: 目標外部請求 URL。
        allowed_hosts: 選填之額外或限縮主機名稱白名單，未提供時採用全域官方白名單。
        allow_http: 是否允許純 HTTP（預設 False，僅允許 HTTPS）。
        resolve_dns: 是否主動解析 DNS 並阻擋指向內網 IP 之目標。

    回傳：
        經過去除空白驗證通過的原始 URL。
    """
    candidate = str(url or "").strip()
    if not candidate:
        raise UnsafeURLError("外部請求 URL 不可為空")

    parsed = urlparse(candidate)
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        raise UnsafeURLError(f"不允許的協定：{parsed.scheme}")

    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        raise UnsafeURLError("禁止連線至本機迴路主機")

    # 阻擋字面 IP 存取（防範 169.254.169.254 雲端中繼資料與內網探測）
    try:
        ipaddress.ip_address(host)
        raise UnsafeURLError("禁止直接以 IP 位址發起外部連線")
    except ValueError:
        pass

    whitelist = {str(h).strip().lower() for h in allowed_hosts} if allowed_hosts is not None else ALLOWED_EXTERNAL_HOSTS
    if host not in whitelist:
        raise UnsafeURLError(f"主機不在白名單內：{host}")

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
            for _, _, _, _, sockaddr in infos:
                if _is_forbidden_ip(sockaddr[0]):
                    raise UnsafeURLError(f"DNS 解析指向受限制位址：{host}")
        except socket.gaierror as exc:
            raise UnsafeURLError(f"無法解析主機名稱 {host}: {exc}") from exc

    return candidate


def _make_redirect_guard(allowed_hosts: Optional[Iterable[str]], allow_http: bool):
    """建立 requests response hook，於重定向前驗證跳轉目標 URL 符合白名單。"""
    def _hook(resp: requests.Response, *args, **kwargs):
        if resp.is_redirect or resp.is_permanent_redirect:
            loc = resp.headers.get("Location")
            if loc:
                next_url = requests.compat.urljoin(resp.url, loc)
                validate_external_url(next_url, allowed_hosts=allowed_hosts, allow_http=allow_http)
    return _hook


def create_secure_requests_session(
    headers: Optional[Mapping[str, str]] = None,
    retries: int = 3,
    backoff_factor: float = 0.8,
    allowed_hosts: Optional[Iterable[str]] = None,
    allow_http: bool = False,
) -> requests.Session:
    """
    建立啟用 certifi TLS 驗證、重試退避與 SSRF 重定向防禦之 requests Session。

    回傳：
        已設定好憑證與安全 Hook 的 requests.Session 實例。
    """
    session = requests.Session()
    session.verify = get_tls_ca_bundle()
    retry_cfg = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD", "POST"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_cfg)
    session.mount("https://", adapter)
    if allow_http:
        session.mount("http://", adapter)
    if headers:
        session.headers.update(dict(headers))
    session.hooks["response"].append(_make_redirect_guard(allowed_hosts, allow_http))
    return session


def create_secure_curl_session(
    impersonate: str = "chrome",
    headers: Optional[Mapping[str, str]] = None,
):
    """
    建立啟用 certifi TLS 驗證之 curl_cffi Session（供 yfinance 等反偵測請求使用）。

    回傳：
        設定 verify=certifi.where() 的 curl_cffi.requests.Session 實例。
    """
    from curl_cffi.requests import Session as CurlSession

    session = CurlSession(impersonate=impersonate, verify=get_tls_ca_bundle())
    if headers:
        session.headers.update(dict(headers))
    return session


def safe_http_get(
    url: str,
    *,
    session: Optional[requests.Session] = None,
    headers: Optional[Mapping[str, str]] = None,
    params: Optional[Mapping[str, Any]] = None,
    timeout: Tuple[int, int] = DEFAULT_HTTP_TIMEOUT,
    allowed_hosts: Optional[Iterable[str]] = None,
    allow_http: bool = False,
    stream: bool = False,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> requests.Response:
    """
    執行具 SSRF 白名單檢查、TLS 驗證與回應大小防禦之 GET 請求。

    回傳：
        通過驗證之 requests.Response 物件。
    """
    validated_url = validate_external_url(url, allowed_hosts=allowed_hosts, allow_http=allow_http)
    own_session = session is None
    sess = session or create_secure_requests_session(
        headers=headers, allowed_hosts=allowed_hosts, allow_http=allow_http
    )
    try:
        req_headers = dict(headers) if (headers and not own_session) else None
        resp = sess.get(
            validated_url,
            headers=req_headers,
            params=params,
            timeout=timeout,
            verify=get_tls_ca_bundle(),
            stream=stream,
        )
        validate_external_url(resp.url, allowed_hosts=allowed_hosts, allow_http=allow_http)
        content_len = resp.headers.get("Content-Length")
        if content_len and content_len.isdigit() and int(content_len) > max_bytes:
            resp.close()
            raise ValueError(f"外部回應體積超過安全上限 ({content_len} > {max_bytes})")
        return resp
    finally:
        if own_session and not stream:
            sess.close()


def safe_http_post(
    url: str,
    *,
    session: Optional[requests.Session] = None,
    headers: Optional[Mapping[str, str]] = None,
    data: Any = None,
    json_payload: Any = None,
    timeout: Tuple[int, int] = DEFAULT_HTTP_TIMEOUT,
    allowed_hosts: Optional[Iterable[str]] = None,
) -> requests.Response:
    """
    執行具 SSRF 白名單檢查與 TLS 驗證之 POST 請求。

    回傳：
        通過驗證之 requests.Response 物件。
    """
    validated_url = validate_external_url(url, allowed_hosts=allowed_hosts, allow_http=False)
    own_session = session is None
    sess = session or create_secure_requests_session(headers=headers, allowed_hosts=allowed_hosts)
    try:
        req_headers = dict(headers) if (headers and not own_session) else None
        resp = sess.post(
            validated_url,
            headers=req_headers,
            data=data,
            json=json_payload,
            timeout=timeout,
            verify=get_tls_ca_bundle(),
        )
        validate_external_url(resp.url, allowed_hosts=allowed_hosts, allow_http=False)
        return resp
    finally:
        if own_session:
            sess.close()


def validate_ticker_symbol(symbol: str) -> str:
    """
    以 Unicode NFKC 與嚴格白名單正則驗證股票代號，阻擋 SQL／指令注入字元。

    回傳：
        標準化大寫股票代號。
    """
    norm = unicodedata.normalize("NFKC", str(symbol or "")).strip().upper()
    if not _TICKER_RE.match(norm):
        raise ValueError(f"非法股票代號格式：{norm!r}")
    return norm


def normalize_prompt_text(text: Any, max_chars: int = 300) -> str:
    """
    對送入 LLM Prompt 之狀態文字或外部摘要進行控制字元移除與 Prompt Injection 過濾。

    回傳：
        淨化且截斷後之安全文字。
    """
    if text is None:
        return ""
    norm = unicodedata.normalize("NFKC", str(text))
    cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]", "", norm)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[已過濾指令字樣]", cleaned)
    return cleaned.strip()[:max_chars]


def redact_error_summary(exc: Exception, max_chars: int = 120) -> str:
    """
    脫敏例外訊息：移除檔案路徑、SQL 關鍵片段與連線資訊，避免內部細節外洩。

    回傳：
        可安全記錄或回傳之精簡錯誤摘要。
    """
    raw = str(exc or type(exc).__name__)
    redacted = re.sub(r"[A-Za-z]:\\[^\s'\"]+|/(?:app|opt|usr|var|etc)/[^\s'\"]+", "[PATH]", raw)
    redacted = re.sub(r"(?i)(select|insert|update|delete|from|where)\b[^;,\n]{0,80}", "[SQL]", redacted)
    redacted = re.sub(r"(?i)(password|token|key|secret)\s*=\s*\S+", r"\1=[REDACTED]", redacted)
    return normalize_prompt_text(f"{type(exc).__name__}: {redacted}", max_chars=max_chars)


def _finite_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def normalize_dividend_yield_pct(
    dividend_yield: Any = None,
    trailing_annual_dividend_yield: Any = None,
    dividend_rate: Any = None,
    price: Any = None,
    yf_major_version: Optional[int] = None,
) -> Optional[float]:
    """
    統一正規化殖利率為「百分比數值」(例如 1.65% 回傳 1.65)。

    解決 yfinance>=1.x 的 info['dividendYield'] 已直接為百分比（例如 0.31、1.65），
    而 trailingAnnualDividendYield 為小數（例如 0.0031、0.01674）所導致的 100 倍單位溢位問題。
    同時實施 [0.0, 30.0] 合理區間防呆。
    """
    raw_dy = _finite_float_or_none(dividend_yield)
    raw_ty = _finite_float_or_none(trailing_annual_dividend_yield)
    raw_rate = _finite_float_or_none(dividend_rate)
    raw_price = _finite_float_or_none(price)

    # 計算來自 trailingAnnualDividendYield 的百分比參考值（Yahoo 此欄位為小數比例，如 0.01674）
    ty_pct: Optional[float] = None
    if raw_ty is not None and raw_ty >= 0:
        ty_pct = raw_ty * 100.0 if raw_ty < 0.35 else raw_ty

    # 若具備每股年配息與現價，建立額外數量級參考基準
    rate_pct: Optional[float] = None
    if raw_rate is not None and raw_price is not None and raw_rate >= 0 and raw_price > 0:
        rate_pct = (raw_rate / raw_price) * 100.0

    ref_pct = rate_pct if (rate_pct is not None and rate_pct > 0) else ty_pct

    candidate: Optional[float] = None
    if raw_dy is not None and raw_dy >= 0:
        if ref_pct is not None and ref_pct > 0:
            # 比較「已為百分比」與「小數需 *100」何者數量級接近參考基準
            candidate = raw_dy if abs(raw_dy - ref_pct) <= abs(raw_dy * 100.0 - ref_pct) else raw_dy * 100.0
        else:
            # 無參考基準時：依 yfinance 主版本判定（1.x+ 原生即百分比，0.x 為小數）
            is_modern_yf = (yf_major_version is not None and yf_major_version >= 1)
            candidate = raw_dy if is_modern_yf else (raw_dy * 100.0 if raw_dy < 0.35 else raw_dy)
    elif ref_pct is not None:
        candidate = ref_pct

    if candidate is None or not math.isfinite(candidate):
        return None
    if candidate < 0.0 or candidate > 30.0:
        return None
    return round(float(candidate), 4)


def json_safe_value(val: Any, round_digits: int = 4) -> Any:
    """
    將 Decimal、NumPy 標量/陣列、NaN、Inf、Timestamp 與 datetime 安全轉換為標準 Python JSON 型別。

    確保回傳物件不含 np.float64/np.int64/NaN/Inf，可直接搭配 json.dumps(..., allow_nan=False)。
    """
    if val is None or val is pd.NaT or val is pd.NA:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (np.floating, Decimal)):
        f = float(val)
        return None if not math.isfinite(f) else round(f, round_digits)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return None if not math.isfinite(val) else round(val, round_digits)
    if isinstance(val, (datetime, date, pd.Timestamp)):
        if pd.isna(val):
            return None
        return val.strftime("%Y-%m-%d")
    if isinstance(val, np.ndarray):
        return [json_safe_value(x, round_digits=round_digits) for x in val.tolist()]
    if isinstance(val, dict):
        return {str(k): json_safe_value(v, round_digits=round_digits) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [json_safe_value(x, round_digits=round_digits) for x in val]
    return str(val)


def get_shared_redis_client():
    """取得跨容器共用之 Redis 連線實例，連線失敗時安全回傳 None。"""
    try:
        import os
        import redis
        broker_url = None
        try:
            from django.conf import settings
            if settings.configured:
                broker_url = getattr(settings, "CELERY_BROKER_URL", None)
        except Exception:
            pass
        if not broker_url:
            broker_url = os.getenv("CELERY_BROKER_URL", "redis://127.0.0.1:6379/0")
        client = redis.Redis.from_url(broker_url, socket_timeout=2, socket_connect_timeout=2)
        client.ping()
        return client
    except Exception:
        return None


def _get_local_429_lock_path():
    """回傳本機檔案系統備援 429 冷卻旗標路徑。"""
    import tempfile
    from pathlib import Path
    return Path(tempfile.gettempdir()) / "stock_cost_yf_429.lock"


def is_yfinance_cooldown_active(cooldown_seconds: int = YFINANCE_429_DEFAULT_TTL) -> bool:
    """檢查是否處於跨容器共享之 Yahoo Finance 429 全域冷卻期間。"""
    client = get_shared_redis_client()
    if client is not None:
        try:
            # Redis 可用時以跨容器單一狀態為準，避免殘留本機鎖定檔造成誤判
            return bool(client.get(YFINANCE_429_COOLDOWN_KEY))
        except Exception:
            pass

    lock_path = _get_local_429_lock_path()
    try:
        if lock_path.exists():
            import time
            if time.time() - lock_path.stat().st_mtime < max(30, int(cooldown_seconds)):
                return True
    except Exception:
        pass
    return False


def trigger_yfinance_cooldown(ttl_seconds: int = YFINANCE_429_DEFAULT_TTL, reason: str = "429") -> None:
    """寫入跨容器 Redis 之 Yahoo Finance 429 全域冷卻旗標，Redis 不可用時退回本機鎖定檔。"""
    safe_ttl = max(30, int(ttl_seconds))
    client = get_shared_redis_client()
    if client is not None:
        try:
            client.set(YFINANCE_429_COOLDOWN_KEY, str(reason or "429")[:64], ex=safe_ttl)
            return
        except Exception:
            pass

    lock_path = _get_local_429_lock_path()
    try:
        import time
        lock_path.write_text(str(time.time()), encoding="utf-8")
    except Exception:
        pass


def clear_yfinance_cooldown() -> None:
    """清除 Yahoo Finance 429 冷卻旗標（供測試與手動復原使用）。"""
    client = get_shared_redis_client()
    if client is not None:
        try:
            client.delete(YFINANCE_429_COOLDOWN_KEY)
        except Exception:
            pass
    lock_path = _get_local_429_lock_path()
    try:
        if lock_path.exists():
            lock_path.unlink()
    except Exception:
        pass
