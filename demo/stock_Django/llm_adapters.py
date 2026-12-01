# -*- coding: utf-8 -*-
"""
LLM 雙軌適配器與自適應模型探索模組 (Dual-Track Adaptive LLM Adapters)
支援容器化與本地混合環境：
- 模型探索與路由：AdaptiveModelRegistry (動態探索 Gemini /v1beta/models 與 Ollama /api/tags，具 TTL 快取與任務分級排序)
- 主軌道：GeminiNativeAdapter (官方 REST API，思考模型輸出預算防禦、多模型自動順延備援)
- 備援軌道：OllamaFallbackAdapter (host.docker.internal 穿透，支援輕量優先、think=false 加速與 120s 逾時防護)
- 熔斷保護：PerModelCircuitBreaker (依 provider:model_id 獨立追蹤 CLOSED / OPEN / HALF_OPEN 三態)
- 防禦機制：Unicode NFC 正規化、Markdown Wrapper 剝離、JSON 結構校驗與零崩潰降級保護
"""

import abc
import json
import logging
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests.exceptions import ConnectionError, Timeout

logger = logging.getLogger(__name__)
_ADAPTER_TLS = threading.local()


def _check_quota_safe(task_type: str) -> Dict[str, Any]:
    """安全檢查全域 AI 用量限額，未啟動 Django 時自動放行避免阻斷單元測試。"""
    try:
        from llm_wiki.services.usage_tracker import check_quota
        return check_quota(task_type=task_type)
    except Exception:
        return {"allowed": True, "status": "ok", "recommended_track": task_type, "message": ""}


def _record_usage_safe(
    *,
    source_module: str,
    provider: str,
    model_id: str,
    task_type: str,
    ticker: str = "",
    usage_metadata: Optional[Dict[str, Any]] = None,
    latency_ms: int = 0,
    success: bool = True,
    error_code: str = "",
) -> Optional[Dict[str, Any]]:
    """安全寫入全域 AI 用量帳本並記錄至目前執行緒中繼資料。"""
    try:
        from llm_wiki.services.usage_tracker import record_ai_usage
        summary = record_ai_usage(
            source_module=source_module,
            provider=provider,
            model_id=model_id,
            task_type=task_type,
            ticker=ticker,
            usage_metadata=usage_metadata,
            latency_ms=latency_ms,
            success=success,
            error_code=error_code,
        )
    except Exception:
        summary = {
            "provider": provider,
            "model_id": model_id,
            "prompt_tokens": int((usage_metadata or {}).get("promptTokenCount") or 0),
            "candidates_tokens": int((usage_metadata or {}).get("candidatesTokenCount") or 0),
            "thoughts_tokens": int((usage_metadata or {}).get("thoughtsTokenCount") or 0),
            "total_tokens": int((usage_metadata or {}).get("totalTokenCount") or 0),
            "estimated_cost_usd": 0.0,
            "latency_ms": int(latency_ms),
        }
    _ADAPTER_TLS.last_call_info = summary
    return summary


def get_last_llm_call_info() -> Optional[Dict[str, Any]]:
    """取得目前執行緒最後一次 LLM 呼叫的模型與 Token 統計資訊。"""
    return getattr(_ADAPTER_TLS, "last_call_info", None)


# ==============================================================================
# 1. 資料結構與輔助函式
# ==============================================================================

@dataclass(frozen=True)
class ModelDescriptor:
    """統一描述雲端與本地模型之能力與限制中繼資料"""
    provider: str               # "gemini" | "ollama"
    model_id: str               # 例如 "gemini-4-hydrogen", "gemma4:e4b"
    display_name: str           # 友善顯示名稱
    input_token_limit: int = 1048576
    output_token_limit: int = 8192
    thinking: Optional[bool] = None
    size_bytes: int = 0

    @property
    def key(self) -> str:
        """回傳跨供應商唯一鍵值 (provider:model_id)"""
        return f"{self.provider}:{self.model_id}"


def format_model_display_name(model_id: str, registry_display_name: Optional[str] = None) -> str:
    """將模型識別碼轉換為可讀顯示名稱，避免依賴硬編碼對照表"""
    if registry_display_name and registry_display_name.strip():
        return registry_display_name.strip()
    clean_id = (model_id or "").replace("models/", "").strip()
    if not clean_id:
        return "Unknown Model"
    tokens = clean_id.replace(":", " ").replace("-", " ").split()
    formatted: List[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in ("it", "tts", "a4b", "e4b", "cpu", "latest"):
            formatted.append(tok.upper() if low in ("it", "tts", "cpu") else tok)
        elif re.match(r"^\d+(\.\d+)?[bm]?$", low):
            formatted.append(tok.upper() if low.endswith(("b", "m")) else tok)
        else:
            formatted.append(tok.capitalize())
    return " ".join(formatted)


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("true", "1", "yes", "on")


def _env_int(name: str, default: int, min_val: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return max(min_val, int(raw.strip()))
    except (ValueError, TypeError):
        return default


# ==============================================================================
# 2. 抽象介面 (Abstract Base Class)
# ==============================================================================

class AbstractLLMAdapter(abc.ABC):
    """LLM 適配器抽象基類"""

    @abc.abstractmethod
    def generate_text(self, prompt: str, **kwargs) -> Optional[str]:
        """生成純文字回應"""
        pass

    @abc.abstractmethod
    def generate_json(self, prompt: str, **kwargs) -> Optional[Dict[str, Any]]:
        """生成結構化 JSON 回應"""
        pass

    @abc.abstractmethod
    def get_status(self) -> str:
        """返回適配器當前狀態"""
        pass


# ==============================================================================
# 3. 熔斷器與單模型冷卻管理 (Per-Model Circuit Breaker)
# ==============================================================================

class LLMCircuitBreaker:
    """
    三態熔斷器機制：
    - CLOSED：正常運行，計數失敗次數
    - OPEN：連續失敗達閥值，暫時跳過該模型
    - HALF_OPEN：冷卻時間過後，允許單次探測請求
    """
    STATE_CLOSED = "CLOSED"
    STATE_OPEN = "OPEN"
    STATE_HALF_OPEN = "HALF_OPEN"

    def __init__(self, failure_threshold: int = 2, recovery_timeout: float = 60.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.state = self.STATE_CLOSED
        self.last_state_change = time.time()

    def can_execute(self) -> bool:
        now = time.time()
        if self.state == self.STATE_CLOSED:
            return True
        if self.state == self.STATE_OPEN:
            if now - self.last_state_change > self.recovery_timeout:
                logger.info("[CircuitBreaker] 冷卻時間已達，狀態由 OPEN 轉為 HALF_OPEN 進行探測。")
                self.state = self.STATE_HALF_OPEN
                self.last_state_change = now
                return True
            return False
        if self.state == self.STATE_HALF_OPEN:
            return True
        return True

    def record_success(self):
        if self.state != self.STATE_CLOSED:
            logger.info("[CircuitBreaker] 探測呼叫成功，狀態恢復為 CLOSED。")
        self.failure_count = 0
        self.state = self.STATE_CLOSED
        self.last_state_change = time.time()

    def record_failure(self):
        self.failure_count += 1
        now = time.time()
        if self.state == self.STATE_HALF_OPEN:
            logger.warning("[CircuitBreaker] HALF_OPEN 探測失敗，立即重置為 OPEN。")
            self.state = self.STATE_OPEN
            self.last_state_change = now
        elif self.failure_count >= self.failure_threshold:
            logger.warning(f"[CircuitBreaker] 連續失敗達 {self.failure_count} 次，進入 OPEN 冷卻狀態。")
            self.state = self.STATE_OPEN
            self.last_state_change = now


class PerModelCircuitBreaker:
    """依 provider:model_id 獨立管理熔斷狀態，避免單一模型故障影響整條軌道"""

    def __init__(self, failure_threshold: int = 2, recovery_timeout: float = 60.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._lock = threading.Lock()
        self._breakers: Dict[str, LLMCircuitBreaker] = {}

    def _get(self, model_key: str) -> LLMCircuitBreaker:
        if model_key not in self._breakers:
            self._breakers[model_key] = LLMCircuitBreaker(
                failure_threshold=self.failure_threshold,
                recovery_timeout=self.recovery_timeout,
            )
        return self._breakers[model_key]

    def can_execute(self, model_key: str = "default") -> bool:
        with self._lock:
            return self._get(model_key).can_execute()

    def record_success(self, model_key: str = "default"):
        with self._lock:
            breaker = self._get(model_key)
            was_open = breaker.state != LLMCircuitBreaker.STATE_CLOSED
            breaker.record_success()
            if was_open:
                logger.info(f"[CircuitBreaker] 模型 {model_key} 已恢復正常 (CLOSED)。")

    def record_failure(self, model_key: str = "default", force_open: bool = False):
        with self._lock:
            breaker = self._get(model_key)
            if force_open:
                breaker.failure_count = breaker.failure_threshold
                breaker.state = LLMCircuitBreaker.STATE_OPEN
                breaker.last_state_change = time.time()
                logger.warning(f"[CircuitBreaker] 模型 {model_key} 觸發不可恢復錯誤，立即進入 OPEN 冷卻。")
            else:
                prev_state = breaker.state
                breaker.record_failure()
                if prev_state != breaker.state and breaker.state == LLMCircuitBreaker.STATE_OPEN:
                    logger.warning(f"[CircuitBreaker] 模型 {model_key} 已切換至 OPEN 冷卻狀態。")

    def get_state(self, model_key: str) -> str:
        with self._lock:
            return self._get(model_key).state

    def summary(self) -> str:
        with self._lock:
            if not self._breakers:
                return "CLOSED (Idle)"
            open_models = [k for k, b in self._breakers.items() if b.state == LLMCircuitBreaker.STATE_OPEN]
            if not open_models:
                return f"CLOSED ({len(self._breakers)} tracked)"
            return f"OPEN={open_models}"


# ==============================================================================
# 4. 自適應模型探索與註冊中心 (AdaptiveModelRegistry)
# ==============================================================================

class AdaptiveModelRegistry:
    """
    集中式模型探索與任務路由註冊中心：
    - 動態查詢 Gemini /v1beta/models 與 Ollama /api/tags
    - 白名單 + 專職模態排除過濾，防止誤選 TTS / 圖像 / 向量模型
    - 依任務類型 (reasoning / fast) 與語意版本動態排序
    - 支援 TTL 快取與 API 失效時之靜態安全名單回退
    """
    GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    # 專職非純文字分析模型排除清單（依小寫比對）
    GEMINI_EXCLUDED_SUBSTRINGS = (
        "-tts",
        "-image",
        "image-preview",
        "nano-banana",
        "lyria",
        "transcribe",
        "robotics",
        "computer-use",
        "deep-research",
        "omni",
        "embedding",
        "antigravity",
        "aqa",
    )

    GEMINI_STATIC_FALLBACK: List[ModelDescriptor] = [
        ModelDescriptor("gemini", "gemini-flash-latest", "Gemini Flash Latest", 1048576, 65536, True),
        ModelDescriptor("gemini", "gemini-pro-latest", "Gemini Pro Latest", 1048576, 65536, True),
        ModelDescriptor("gemini", "gemini-3.8-flash", "Gemini 3.8 Flash", 1048576, 65536, True),
        ModelDescriptor("gemini", "gemini-3.5-flash", "Gemini 3.5 Flash", 1048576, 65536, True),
        ModelDescriptor("gemini", "gemini-2.5-flash", "Gemini 2.5 Flash", 1048576, 65536, True),
        ModelDescriptor("gemini", "gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview", 1048576, 65536, True),
        ModelDescriptor("gemini", "gemma-4-31b-it", "Gemma 4 31B IT", 262144, 32768, True),
    ]

    OLLAMA_STATIC_FALLBACK: List[ModelDescriptor] = [
        ModelDescriptor("ollama", "gemma4:e4b", "Gemma4 e4b Local", 131072, 8192, True, 9_600_000_000),
        ModelDescriptor("ollama", "qwen2.5:7b", "Qwen 2.5 7B Local", 32768, 8192, False, 4_700_000_000),
        ModelDescriptor("ollama", "deepseek-r1:8b", "DeepSeek R1 8B Local", 32768, 8192, True, 4_900_000_000),
    ]

    _lock = threading.Lock()
    _gemini_cache: Dict[str, Any] = {"models": [], "expires_at": 0.0, "from_api": False}
    _ollama_cache: Dict[str, Any] = {"models": [], "expires_at": 0.0, "from_api": False, "base_url": ""}

    @classmethod
    def invalidate_cache(cls):
        """清除探索快取，強制下次請求重新探索"""
        with cls._lock:
            cls._gemini_cache = {"models": [], "expires_at": 0.0, "from_api": False}
            cls._ollama_cache = {"models": [], "expires_at": 0.0, "from_api": False, "base_url": ""}

    @classmethod
    def _is_valid_gemini_text_model(cls, raw_model: Dict[str, Any]) -> bool:
        methods = raw_model.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            return False
        name = (raw_model.get("name") or "").replace("models/", "").strip().lower()
        if not name or not (name.startswith("gemini-") or name.startswith("gemma-")):
            return False
        return not any(bad in name for bad in cls.GEMINI_EXCLUDED_SUBSTRINGS)

    @classmethod
    def _parse_version_tuple(cls, model_id: str) -> Tuple[int, int]:
        low = model_id.lower()
        m = re.search(r"(?:gemini|gemma)-(\d+)(?:\.(\d+))?", low)
        if m:
            major = int(m.group(1))
            minor = int(m.group(2)) if m.group(2) is not None else 0
            return (major, minor)
        # 官方滾動別名排在 3.x 明細版本之上、4.x+ 之下
        if low.endswith("-latest"):
            return (3, 99)
        return (0, 0)

    @classmethod
    def _gemini_rank_key(cls, desc: ModelDescriptor, task_type: str) -> Tuple[Any, ...]:
        low = desc.model_id.lower()
        is_gemini = 1 if low.startswith("gemini-") else 0
        is_stable = 0 if ("preview" in low or "exp" in low) else 1
        version = cls._parse_version_tuple(low)

        is_lite = "lite" in low
        is_customtools = "customtools" in low
        is_flash = "flash" in low
        is_pro = "pro" in low
        is_hydrogen = "hydrogen" in low
        is_carbon = "carbon" in low
        is_fast_g4 = any(el in low for el in ("neon", "argon"))

        if task_type == "fast":
            if is_flash and not is_lite:
                tier = 5
            elif is_fast_g4:
                tier = 4
            elif is_flash and is_lite:
                tier = 3
            elif is_hydrogen or is_carbon or (is_pro and not is_customtools):
                tier = 2
            elif is_customtools:
                tier = 1
            else:
                tier = 0
            return (is_gemini, tier, version, is_stable, desc.output_token_limit, desc.model_id)

        # task_type == "reasoning" (預設)
        if is_hydrogen:
            tier = 6
        elif is_pro and not is_customtools:
            tier = 5
        elif is_carbon:
            tier = 4
        elif (is_flash and not is_lite) or is_fast_g4:
            tier = 3
        elif is_customtools:
            tier = 2
        elif is_lite:
            tier = 1
        else:
            tier = 0
        return (is_gemini, version, tier, is_stable, desc.output_token_limit, desc.model_id)

    @classmethod
    def _fetch_gemini_models_from_api(cls, api_key: str) -> Tuple[List[ModelDescriptor], bool]:
        if not api_key or not _env_flag("LLM_AUTO_DISCOVERY", True):
            return list(cls.GEMINI_STATIC_FALLBACK), False

        discovered: List[ModelDescriptor] = []
        page_token: Optional[str] = None
        headers = {"x-goog-api-key": api_key}
        for _ in range(5):
            params: Dict[str, Any] = {"pageSize": 100}
            if page_token:
                params["pageToken"] = page_token
            try:
                resp = requests.get(cls.GEMINI_MODELS_URL, headers=headers, params=params, timeout=5)
                if resp.status_code in (429, 503):
                    logger.warning(f"[AdaptiveRegistry] Gemini ListModels 限流或忙碌 (HTTP {resp.status_code})，稍後重試。")
                    time.sleep(0.5)
                    resp = requests.get(cls.GEMINI_MODELS_URL, headers=headers, params=params, timeout=5)
                if resp.status_code != 200:
                    logger.warning(f"[AdaptiveRegistry] Gemini ListModels 回傳 HTTP {resp.status_code}，退回靜態名單。")
                    return list(cls.GEMINI_STATIC_FALLBACK), False

                payload = resp.json()
                for raw in payload.get("models", []):
                    if not cls._is_valid_gemini_text_model(raw):
                        continue
                    model_id = (raw.get("name") or "").replace("models/", "").strip()
                    discovered.append(
                        ModelDescriptor(
                            provider="gemini",
                            model_id=model_id,
                            display_name=format_model_display_name(model_id, raw.get("displayName")),
                            input_token_limit=int(raw.get("inputTokenLimit") or 1048576),
                            output_token_limit=int(raw.get("outputTokenLimit") or 8192),
                            thinking=raw.get("thinking"),
                        )
                    )
                page_token = payload.get("nextPageToken")
                if not page_token:
                    break
            except Exception as e:
                logger.warning(f"[AdaptiveRegistry] Gemini ListModels 探索失敗 ({e})，退回靜態名單。")
                return list(cls.GEMINI_STATIC_FALLBACK), False

        if not discovered:
            logger.warning("[AdaptiveRegistry] Gemini ListModels 回傳有效純文字模型為空，退回靜態名單。")
            return list(cls.GEMINI_STATIC_FALLBACK), False

        logger.info(f"[AdaptiveRegistry] 動態探索完成，共取得 {len(discovered)} 個 Gemini 可用文字模型。")
        return discovered, True

    @classmethod
    def get_gemini_candidates(
        cls,
        api_key: str,
        task_type: str = "reasoning",
        preferred_model: Optional[str] = None,
    ) -> List[ModelDescriptor]:
        """取得依任務排序後的 Gemini 候選清單（環境變數作為第 1 偏好，不鎖死單一模型）"""
        ttl = _env_int("LLM_REGISTRY_TTL", 900, min_val=30)
        now = time.time()

        with cls._lock:
            cache_valid = bool(cls._gemini_cache["models"]) and now < cls._gemini_cache["expires_at"]
            if cache_valid:
                models = list(cls._gemini_cache["models"])
                from_api = bool(cls._gemini_cache["from_api"])
            else:
                models, from_api = cls._fetch_gemini_models_from_api(api_key)
                effective_ttl = ttl if from_api else min(ttl, 60)
                cls._gemini_cache = {
                    "models": list(models),
                    "expires_at": now + effective_ttl,
                    "from_api": from_api,
                }

        ranked = sorted(models, key=lambda d: cls._gemini_rank_key(d, task_type), reverse=True)
        pref = (preferred_model or "").replace("models/", "").strip()
        if not pref:
            return ranked

        by_id = {d.model_id: d for d in ranked}
        if pref in by_id:
            return [by_id[pref]] + [d for d in ranked if d.model_id != pref]

        # 若動態探索成功且指定模型已不在可用清單中，記錄警告並直接跳過無效 404 請求
        if from_api:
            logger.warning(
                f"[AdaptiveRegistry] 指定模型 '{pref}' 未出現於目前 API 可用模型清單，自動切換至動態排序候選。"
            )
            return ranked

        # 離線或探索未啟用時保留偏好模型在首位並附加靜態兜底
        pref_desc = ModelDescriptor("gemini", pref, format_model_display_name(pref), 1048576, 8192, None)
        return [pref_desc] + [d for d in ranked if d.model_id != pref]

    @classmethod
    def _ollama_rank_key(cls, desc: ModelDescriptor) -> Tuple[Any, ...]:
        low = desc.model_id.lower()
        size_gb = desc.size_bytes / (1024 ** 3) if desc.size_bytes else 8.0
        # 12 GB 以內優先，避免在 8 GB VRAM 設備與 TensorFlow 競爭時發生嚴重 OOM/溢位交換
        fits_lightweight = 1 if size_gb <= 12.0 else 0
        not_cpu_variant = 0 if "-cpu" in low else 1
        is_gemma4_e4b = 1 if "gemma4:e4b" in low else 0
        is_qwen = 1 if "qwen" in low else 0
        is_gemma = 1 if "gemma" in low else 0
        # 體積較小者優先（轉為負值以配合 reverse=True）
        return (fits_lightweight, not_cpu_variant, is_gemma4_e4b, is_qwen, is_gemma, -size_gb, desc.model_id)

    @classmethod
    def _fetch_ollama_models_from_api(cls, base_url: str) -> Tuple[List[ModelDescriptor], bool]:
        if not _env_flag("LLM_AUTO_DISCOVERY", True):
            return list(cls.OLLAMA_STATIC_FALLBACK), False

        try:
            resp = requests.get(f"{base_url}/api/tags", timeout=3)
            if resp.status_code != 200:
                return list(cls.OLLAMA_STATIC_FALLBACK), False

            raw_models = resp.json().get("models", [])
            discovered: List[ModelDescriptor] = []
            for item in raw_models:
                name = (item.get("name") or "").strip()
                if not name:
                    continue
                low = name.lower()
                if any(bad in low for bad in ("embed", "rerank", "whisper", "llava")):
                    continue
                size_bytes = int(item.get("size") or 0)
                is_thinking = any(tag in low for tag in ("gemma4", "deepseek-r1", "qwen3"))
                discovered.append(
                    ModelDescriptor(
                        provider="ollama",
                        model_id=name,
                        display_name=f"{format_model_display_name(name)} (Ollama)",
                        input_token_limit=32768,
                        output_token_limit=8192,
                        thinking=is_thinking,
                        size_bytes=size_bytes,
                    )
                )
            if discovered:
                return discovered, True
        except Exception as e:
            logger.debug(f"[AdaptiveRegistry] 探索 Ollama 已安裝模型失敗 ({base_url}): {e}")

        return list(cls.OLLAMA_STATIC_FALLBACK), False

    @classmethod
    def get_ollama_candidates(
        cls,
        base_url: str,
        preferred_model: Optional[str] = None,
    ) -> List[ModelDescriptor]:
        """取得排序後的本地 Ollama 可用模型候選清單"""
        norm_url = base_url.rstrip("/")
        ttl = _env_int("LLM_REGISTRY_TTL", 900, min_val=30)
        now = time.time()

        with cls._lock:
            cache_valid = (
                bool(cls._ollama_cache["models"])
                and cls._ollama_cache["base_url"] == norm_url
                and now < cls._ollama_cache["expires_at"]
            )
            if cache_valid:
                models = list(cls._ollama_cache["models"])
                from_api = bool(cls._ollama_cache["from_api"])
            else:
                models, from_api = cls._fetch_ollama_models_from_api(norm_url)
                effective_ttl = ttl if from_api else min(ttl, 30)
                cls._ollama_cache = {
                    "models": list(models),
                    "expires_at": now + effective_ttl,
                    "from_api": from_api,
                    "base_url": norm_url,
                }

        ranked = sorted(models, key=cls._ollama_rank_key, reverse=True)
        pref = (preferred_model or os.getenv("OLLAMA_MODEL", "")).strip()
        if not pref:
            return ranked

        by_id = {d.model_id: d for d in ranked}
        if pref in by_id:
            return [by_id[pref]] + [d for d in ranked if d.model_id != pref]

        # 支援前綴比對（如 gemma4:e4b 對應 gemma4:e4b-it）
        for d in ranked:
            if pref in d.model_id:
                return [d] + [item for item in ranked if item.model_id != d.model_id]

        if from_api:
            logger.warning(f"[AdaptiveRegistry] 本地 Ollama 未安裝 '{pref}'，自動順延使用已安裝模型。")
            return ranked

        pref_desc = ModelDescriptor("ollama", pref, f"{format_model_display_name(pref)} (Ollama)", 32768, 8192, True)
        return [pref_desc] + [d for d in ranked if d.model_id != pref]


# ==============================================================================
# 5. 雲端 Gemini 原生適配器 (GeminiNativeAdapter)
# ==============================================================================

class GeminiNativeAdapter(AbstractLLMAdapter):
    """
    使用 Google Generative Language REST API 直接與 Gemini 雲端通訊。
    結合 AdaptiveModelRegistry 與單模型熔斷器，支援動態發現與無縫順延備援。
    """
    DEFAULT_MODELS = [d.model_id for d in AdaptiveModelRegistry.GEMINI_STATIC_FALLBACK]

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.circuit_breaker = PerModelCircuitBreaker(failure_threshold=2, recovery_timeout=60.0)
        self.last_model_display_name: Optional[str] = None
        self.last_model_id: Optional[str] = None
        self.last_usage_metadata: Optional[Dict[str, Any]] = None

    def _get_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        return self.api_key

    @staticmethod
    def _compute_max_output_tokens(desc: ModelDescriptor, override: Optional[int] = None) -> int:
        if override is not None and override > 0:
            return min(override, desc.output_token_limit)
        # 思考模型（或未明示 thinking 的新版模型）需預留足夠預算給 thoughtsTokenCount
        if desc.thinking is False:
            target = 4096
        else:
            target = 8192
        return min(target, max(desc.output_token_limit, 2048))

    @staticmethod
    def _extract_parts_text(parts: List[Dict[str, Any]]) -> str:
        """優先提取非思考段落文本，相容多種 Gemini 回應結構"""
        answer_chunks = [
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought") and p.get("text")
        ]
        if answer_chunks:
            return "\n".join(answer_chunks).strip()
        fallback_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
        return "\n".join(fallback_chunks).strip()

    def _call_gemini_rest(
        self,
        prompt: str,
        desc: ModelDescriptor,
        response_json: bool = False,
        timeout: int = 45,
        max_output_tokens: Optional[int] = None,
        source_module: str = "stock_django",
        task_type: str = "reasoning",
        ticker: str = "",
    ) -> Tuple[Optional[str], Optional[str]]:
        api_key = self._get_api_key()
        if not api_key:
            logger.error("[GeminiNative] 缺失 GEMINI_API_KEY，無法呼叫雲端 API。")
            return None, "NO_API_KEY"

        cleaned_prompt = unicodedata.normalize("NFC", prompt or "")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{desc.model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        generation_config: Dict[str, Any] = {
            "temperature": 0.2,
            "maxOutputTokens": self._compute_max_output_tokens(desc, max_output_tokens),
        }
        if response_json:
            generation_config["responseMimeType"] = "application/json"

        payload = {
            "contents": [{"parts": [{"text": cleaned_prompt}]}],
            "generationConfig": generation_config,
        }

        for attempt in range(2):
            t0 = time.time()
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                latency_ms = int((time.time() - t0) * 1000)
                if resp.status_code == 200:
                    data = resp.json()
                    usage_meta = data.get("usageMetadata") or {}
                    candidates = data.get("candidates", [])
                    if candidates:
                        cand = candidates[0]
                        finish_reason = cand.get("finishReason")
                        parts = cand.get("content", {}).get("parts", [])
                        text_out = self._extract_parts_text(parts) if parts else ""
                        if text_out:
                            self.last_model_id = desc.model_id
                            self.last_usage_metadata = usage_meta
                            _record_usage_safe(
                                source_module=source_module,
                                provider="gemini",
                                model_id=desc.model_id,
                                task_type=task_type,
                                ticker=ticker,
                                usage_metadata=usage_meta,
                                latency_ms=latency_ms,
                                success=True,
                            )
                            return text_out, finish_reason
                        logger.warning(
                            f"[GeminiNative] 模型 {desc.model_id} 回應無有效內容 "
                            f"(finishReason={finish_reason}, usage={usage_meta})"
                        )
                        _record_usage_safe(
                            source_module=source_module,
                            provider="gemini",
                            model_id=desc.model_id,
                            task_type=task_type,
                            ticker=ticker,
                            usage_metadata=usage_meta,
                            latency_ms=latency_ms,
                            success=False,
                            error_code=str(finish_reason or "EMPTY_TEXT"),
                        )
                        self.circuit_breaker.record_failure(desc.key)
                        return None, finish_reason
                    logger.warning(f"[GeminiNative] 模型 {desc.model_id} candidates 為空: {str(data)[:200]}")
                    self.circuit_breaker.record_failure(desc.key)
                    return None, "EMPTY_CANDIDATES"

                if resp.status_code in (429, 503):
                    logger.warning(
                        f"[GeminiNative] 模型 {desc.model_id} 遭遇暫時性錯誤 (HTTP {resp.status_code})，準備重試..."
                    )
                    time.sleep(1.2 * (attempt + 1))
                    continue

                if resp.status_code in (400, 404):
                    logger.warning(
                        f"[GeminiNative] 模型 {desc.model_id} 無法使用或參數不相容 (HTTP {resp.status_code})"
                    )
                    _record_usage_safe(
                        source_module=source_module,
                        provider="gemini",
                        model_id=desc.model_id,
                        task_type=task_type,
                        ticker=ticker,
                        latency_ms=latency_ms,
                        success=False,
                        error_code=f"HTTP_{resp.status_code}",
                    )
                    self.circuit_breaker.record_failure(desc.key, force_open=(resp.status_code == 404))
                    if resp.status_code == 404:
                        AdaptiveModelRegistry.invalidate_cache()
                    return None, f"HTTP_{resp.status_code}"

                logger.error(f"[GeminiNative] 模型 {desc.model_id} 呼叫失敗 HTTP {resp.status_code}: {resp.text[:200]}")
                break
            except (Timeout, ConnectionError) as e:
                logger.warning(
                    f"[GeminiNative] 模型 {desc.model_id} 網路超時或連線異常 (嘗試 {attempt + 1}/2): {e}"
                )
                time.sleep(0.8)
            except Exception as e:
                logger.error(f"[GeminiNative] 模型 {desc.model_id} 未知錯誤: {e}")
                break

        self.circuit_breaker.record_failure(desc.key)
        return None, "REQUEST_FAILED"

    def _get_candidates(self, model: Optional[str], task_type: str) -> List[ModelDescriptor]:
        api_key = self._get_api_key()
        if not api_key:
            return []
        if task_type == "fast":
            preferred = model or os.getenv("GEMINI_NEWS_MODEL")
        elif task_type == "macro":
            preferred = model or os.getenv("GEMINI_MACRO_MODEL") or os.getenv("GEMINI_ADVISOR_MODEL")
        else:
            preferred = model or os.getenv("GEMINI_ADVISOR_MODEL")
        normalized_task = "fast" if task_type == "fast" else "reasoning"
        return AdaptiveModelRegistry.get_gemini_candidates(
            api_key=api_key,
            task_type=normalized_task,
            preferred_model=preferred,
        )

    def generate_text(
        self,
        prompt: str,
        model: Optional[str] = None,
        task_type: str = "reasoning",
        **kwargs,
    ) -> Optional[str]:
        enforce_quota = kwargs.get("enforce_quota", True)
        source_module = str(kwargs.get("source_module") or "stock_django")
        ticker = str(kwargs.get("ticker") or "")
        effective_task = task_type
        effective_model = model

        if enforce_quota:
            quota = _check_quota_safe(task_type)
            if not quota.get("allowed", True):
                logger.warning(f"[GeminiNative] 觸發用量保護阻斷 ({quota.get('message')})，退回本地通道。")
                return None
            if quota.get("recommended_track") == "fast" and task_type != "fast":
                logger.info(f"[GeminiNative] {quota.get('message')}，自動切換為 fast 軌道。")
                effective_task = "fast"
                effective_model = None

        candidates = self._get_candidates(model=effective_model, task_type=effective_task)
        timeout = int(kwargs.get("timeout", 45))
        max_output_tokens = kwargs.get("max_output_tokens")

        for desc in candidates:
            if not self.circuit_breaker.can_execute(desc.key):
                logger.info(f"[GeminiNative] 模型 {desc.model_id} 處於 OPEN 冷卻狀態，自動切換下一候選。")
                continue

            res_text, finish_reason = self._call_gemini_rest(
                prompt,
                desc=desc,
                response_json=False,
                timeout=timeout,
                max_output_tokens=max_output_tokens,
                source_module=source_module,
                task_type=effective_task,
                ticker=ticker,
            )
            if res_text:
                if finish_reason == "MAX_TOKENS" and len(res_text) < 10:
                    logger.warning(f"[GeminiNative] 模型 {desc.model_id} 純文字輸出遭 MAX_TOKENS 嚴重截斷，切換候選。")
                    self.circuit_breaker.record_failure(desc.key)
                    continue
                self.circuit_breaker.record_success(desc.key)
                self.last_model_display_name = desc.display_name
                return res_text
        return None

    def generate_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        task_type: str = "reasoning",
        required_keys: Optional[List[str]] = None,
        **kwargs,
    ) -> Optional[Dict[str, Any]]:
        enforce_quota = kwargs.get("enforce_quota", True)
        source_module = str(kwargs.get("source_module") or "stock_django")
        ticker = str(kwargs.get("ticker") or "")
        effective_task = task_type
        effective_model = model

        if enforce_quota:
            quota = _check_quota_safe(task_type)
            if not quota.get("allowed", True):
                logger.warning(f"[GeminiNative] 觸發用量保護阻斷 ({quota.get('message')})，退回本地通道。")
                return None
            if quota.get("recommended_track") == "fast" and task_type != "fast":
                logger.info(f"[GeminiNative] {quota.get('message')}，自動切換為 fast 軌道。")
                effective_task = "fast"
                effective_model = None

        candidates = self._get_candidates(model=effective_model, task_type=effective_task)
        timeout = int(kwargs.get("timeout", 45))
        max_output_tokens = kwargs.get("max_output_tokens")

        for desc in candidates:
            if not self.circuit_breaker.can_execute(desc.key):
                logger.info(f"[GeminiNative] 模型 {desc.model_id} 處於 OPEN 冷卻狀態，自動切換下一候選。")
                continue

            res_str, finish_reason = self._call_gemini_rest(
                prompt,
                desc=desc,
                response_json=True,
                timeout=timeout,
                max_output_tokens=max_output_tokens,
                source_module=source_module,
                task_type=effective_task,
                ticker=ticker,
            )
            if not res_str:
                continue

            parsed = self._extract_json(res_str, model_name=desc.model_id, finish_reason=finish_reason)
            if not parsed:
                self.circuit_breaker.record_failure(desc.key)
                continue

            if required_keys and not all(k in parsed for k in required_keys):
                logger.warning(
                    f"[GeminiNative] 模型 {desc.model_id} 回傳 JSON 缺少必要欄位 {required_keys}，"
                    f"實際鍵值={list(parsed.keys())}，切換下一候選。"
                )
                self.circuit_breaker.record_failure(desc.key)
                continue

            self.circuit_breaker.record_success(desc.key)
            self.last_model_display_name = desc.display_name
            parsed["_model_source"] = f"Gemini ({desc.model_id})"
            parsed["_model_id"] = desc.model_id
            parsed["_model_display_name"] = desc.display_name
            parsed["_is_fallback"] = False
            parsed["_usage"] = get_last_llm_call_info() or {}
            return parsed

        return None

    @staticmethod
    def _extract_json(
        raw_text: str,
        model_name: str = "unknown",
        finish_reason: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """安全解析 JSON，自動剝離 Markdown 圍欄字串並在截斷或格式異常時記錄明確警告"""
        cleaned = (raw_text or "").strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            logger.warning(
                f"[GeminiNative] JSON 結構不完整（找不到成對大括號）| model={model_name} | "
                f"finishReason={finish_reason} | len={len(cleaned)}"
            )
            return None

        json_substr = cleaned[start:end + 1]
        try:
            parsed = json.loads(json_substr)
            if isinstance(parsed, dict):
                return parsed
            logger.warning(
                f"[GeminiNative] JSON 根節點非 dict ({type(parsed).__name__}) | model={model_name}"
            )
        except Exception as e:
            logger.warning(
                f"[GeminiNative] JSON 解析失敗 ({type(e).__name__}) | model={model_name} | "
                f"finishReason={finish_reason} | len={len(json_substr)}"
            )
        return None

    def get_status(self) -> str:
        return f"GeminiNative (Circuit: {self.circuit_breaker.summary()})"


# ==============================================================================
# 6. 本地 Ollama 備援適配器 (OllamaFallbackAdapter)
# ==============================================================================

class OllamaFallbackAdapter(AbstractLLMAdapter):
    """
    連線至宿主機 Ollama 服務 (預設 http://host.docker.internal:11434)。
    透過 AdaptiveModelRegistry 動態探索已安裝模型並依體積與可用性自動切換。
    """
    DEFAULT_MODELS = [d.model_id for d in AdaptiveModelRegistry.OLLAMA_STATIC_FALLBACK]

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")).rstrip("/")
        self.circuit_breaker = PerModelCircuitBreaker(failure_threshold=2, recovery_timeout=60.0)

    def _resolve_available_models(self, preferred_model: Optional[str] = None) -> List[ModelDescriptor]:
        return AdaptiveModelRegistry.get_ollama_candidates(
            base_url=self.base_url,
            preferred_model=preferred_model,
        )

    def _post_ollama_generate(
        self,
        target_model: str,
        prompt: str,
        response_json: bool,
        timeout: int,
        temperature: float,
    ) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/api/generate"
        num_ctx = _env_int("OLLAMA_NUM_CTX", 4096, min_val=1024)
        disable_thinking = _env_flag("OLLAMA_DISABLE_THINKING", True)

        payload: Dict[str, Any] = {
            "model": target_model,
            "prompt": unicodedata.normalize("NFC", prompt or ""),
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        if response_json:
            payload["format"] = "json"
        if disable_thinking:
            payload["think"] = False

        resp = requests.post(url, json=payload, timeout=timeout)
        # 若目標 Ollama 版本或模型不支援 think 參數，移除後自動重試一次
        if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
            payload.pop("think", None)
            resp = requests.post(url, json=payload, timeout=timeout)

        if resp.status_code == 200:
            return resp.json()

        logger.warning(f"[OllamaFallback] 模型 {target_model} 請求失敗 HTTP {resp.status_code}: {resp.text[:160]}")
        return None

    def generate_text(self, prompt: str, model: Optional[str] = None, timeout: Optional[int] = None, **kwargs) -> Optional[str]:
        effective_timeout = timeout or _env_int("OLLAMA_TIMEOUT", 120, min_val=10)
        candidates = self._resolve_available_models(preferred_model=model)

        for desc in candidates:
            if not self.circuit_breaker.can_execute(desc.key):
                continue
            t0 = time.time()
            try:
                data = self._post_ollama_generate(
                    desc.model_id,
                    prompt=prompt,
                    response_json=False,
                    timeout=effective_timeout,
                    temperature=0.3,
                )
                latency_ms = int((time.time() - t0) * 1000)
                if data:
                    text_out = (data.get("response") or "").strip()
                    if text_out:
                        self.circuit_breaker.record_success(desc.key)
                        _record_usage_safe(
                            source_module=str(kwargs.get("source_module") or "stock_django"),
                            provider="ollama",
                            model_id=desc.model_id,
                            task_type=str(kwargs.get("task_type") or "fallback"),
                            ticker=str(kwargs.get("ticker") or ""),
                            usage_metadata={
                                "promptTokenCount": int(data.get("prompt_eval_count") or 0),
                                "candidatesTokenCount": int(data.get("eval_count") or 0),
                            },
                            latency_ms=latency_ms,
                            success=True,
                        )
                        return text_out
                self.circuit_breaker.record_failure(desc.key)
            except Exception as e:
                logger.warning(f"[OllamaFallback] 無法連線或推論超時 ({self.base_url}, model={desc.model_id}): {e}")
                self.circuit_breaker.record_failure(desc.key)
                if isinstance(e, ConnectionError):
                    break
        return None

    def generate_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        required_keys: Optional[List[str]] = None,
        **kwargs,
    ) -> Optional[Dict[str, Any]]:
        effective_timeout = timeout or _env_int("OLLAMA_TIMEOUT", 120, min_val=10)
        candidates = self._resolve_available_models(preferred_model=model)

        for desc in candidates:
            if not self.circuit_breaker.can_execute(desc.key):
                continue
            t0 = time.time()
            try:
                data = self._post_ollama_generate(
                    desc.model_id,
                    prompt=prompt,
                    response_json=True,
                    timeout=effective_timeout,
                    temperature=0.2,
                )
                latency_ms = int((time.time() - t0) * 1000)
                if not data:
                    self.circuit_breaker.record_failure(desc.key)
                    continue

                raw_response = (data.get("response") or "").strip()
                parsed = GeminiNativeAdapter._extract_json(
                    raw_response,
                    model_name=desc.model_id,
                    finish_reason=data.get("done_reason"),
                )
                if not parsed:
                    self.circuit_breaker.record_failure(desc.key)
                    continue

                if required_keys and not all(k in parsed for k in required_keys):
                    logger.warning(
                        f"[OllamaFallback] 模型 {desc.model_id} 回傳 JSON 缺少必要欄位 {required_keys}，切換下一候選。"
                    )
                    self.circuit_breaker.record_failure(desc.key)
                    continue

                self.circuit_breaker.record_success(desc.key)
                usage_summary = _record_usage_safe(
                    source_module=str(kwargs.get("source_module") or "stock_django"),
                    provider="ollama",
                    model_id=desc.model_id,
                    task_type=str(kwargs.get("task_type") or "fallback"),
                    ticker=str(kwargs.get("ticker") or ""),
                    usage_metadata={
                        "promptTokenCount": int(data.get("prompt_eval_count") or 0),
                        "candidatesTokenCount": int(data.get("eval_count") or 0),
                    },
                    latency_ms=latency_ms,
                    success=True,
                )
                parsed["_model_source"] = f"Ollama Local ({desc.model_id})"
                parsed["_model_id"] = desc.model_id
                parsed["_model_display_name"] = desc.display_name
                parsed["_is_fallback"] = False
                parsed["_usage"] = usage_summary or {}
                return parsed
            except Exception as e:
                logger.warning(f"[OllamaFallback] JSON 生成失敗 ({self.base_url}, model={desc.model_id}): {e}")
                self.circuit_breaker.record_failure(desc.key)
                if isinstance(e, ConnectionError):
                    break
        return None

    def get_status(self) -> str:
        return f"OllamaFallback (Endpoint: {self.base_url}, Circuit: {self.circuit_breaker.summary()})"


# ==============================================================================
# 7. 雙軌統一協調客戶端 (DualTrackLLMClient)
# ==============================================================================

class DualTrackLLMClient:
    """
    雙軌 LLM 協調客戶端：
    優先依任務類型透過 GeminiNativeAdapter 進行雲端動態選模與順延備援，
    若雲端全數失敗或無金鑰則無縫切換至 OllamaFallbackAdapter。
    """
    _instance = None
    _init_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super(DualTrackLLMClient, cls).__new__(cls)
                    cls._instance._init_adapters()
        return cls._instance

    def _init_adapters(self):
        self.primary = GeminiNativeAdapter()
        self.fallback = OllamaFallbackAdapter()

    @staticmethod
    def _strip_cloud_model_arg(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = dict(kwargs)
        model_val = str(cleaned.get("model", "")).lower()
        if model_val.startswith(("gemini", "gemma-")):
            cleaned.pop("model", None)
        cleaned.pop("task_type", None)
        return cleaned

    def generate_text(self, prompt: str, task_type: str = "reasoning", **kwargs) -> str:
        result = self.primary.generate_text(prompt, task_type=task_type, **kwargs)
        if result:
            return result

        logger.info("[DualTrackClient] 雲端主通道未回應，啟用本地 Ollama 備援通道...")
        fallback_kwargs = self._strip_cloud_model_arg(kwargs)
        result = self.fallback.generate_text(prompt, **fallback_kwargs)
        if result:
            return result

        return "外部智慧模型目前處於連線維護中，建議參考客觀技術與基本面指標。"

    def generate_json(
        self,
        prompt: str,
        required_keys: Optional[List[str]] = None,
        task_type: str = "reasoning",
        **kwargs,
    ) -> Dict[str, Any]:
        result = self.primary.generate_json(
            prompt,
            task_type=task_type,
            required_keys=required_keys,
            **kwargs,
        )
        if result and self._validate_keys(result, required_keys):
            return result

        logger.info("[DualTrackClient] 雲端主通道未取得有效結構，切換至本地 Ollama 備援...")
        fallback_kwargs = self._strip_cloud_model_arg(kwargs)
        result = self.fallback.generate_json(
            prompt,
            required_keys=required_keys,
            **fallback_kwargs,
        )
        if result and self._validate_keys(result, required_keys):
            return result

        logger.error("[DualTrackClient] 雙軌通道皆未回傳有效 JSON，返回安全降級結構。")
        return {
            "recommendation": "觀望",
            "score": 50,
            "reason": "目前雲端與本地 AI 模型連線冷卻中，已啟動安全保護機制，建議以客觀均線與財報為準。",
            "details": {
                "technical": "技術面均線與動能維持中性判讀",
                "chips": "籌碼面資料以最新交易所統計為準",
                "sentiment": "輿情情緒面維持中立評級",
                "fundamental": "基本面獲利指標正常載入",
                "macro": "總經政策環境平穩",
            },
            "_model_source": "System Fallback Rule",
            "_model_display_name": "System Fallback Rule",
            "_is_fallback": True,
        }

    @staticmethod
    def _validate_keys(data: Dict[str, Any], required_keys: Optional[List[str]]) -> bool:
        if not required_keys:
            return True
        return all(k in data for k in required_keys)


def get_llm_client() -> DualTrackLLMClient:
    """取得全域雙軌 LLM 客戶端單例"""
    return DualTrackLLMClient()
