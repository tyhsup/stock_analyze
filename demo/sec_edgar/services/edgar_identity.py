"""SEC EDGAR API 身分識別與聯絡資訊環境變數解析共用模組。"""

import logging
import os

from edgar import set_identity

logger = logging.getLogger(__name__)

_DEFAULT_EDGAR_IDENTITY = "QuantitativeResearch contact@example.com"
_DEFAULT_CONTACT_EMAIL = "contact@example.com"


def _first_non_empty_env(*keys: str) -> str:
    """依序從環境變數取得第一個非空白的設定值。"""
    for key in keys:
        val = (os.getenv(key) or "").strip()
        if val:
            return val
    return ""


def configure_edgar_identity() -> str:
    """設定 `edgartools` 所需的 SEC EDGAR User-Agent 身分識別。"""
    identity = _first_non_empty_env("SEC_EDGAR_IDENTITY", "COMPANY_PP_CONTACT_EMAIL")
    if not identity:
        identity = _DEFAULT_EDGAR_IDENTITY
        logger.warning(
            "未設定 SEC_EDGAR_IDENTITY 或 COMPANY_PP_CONTACT_EMAIL 環境變數，使用預設佔位識別值。"
        )
    set_identity(identity)
    return identity


def resolve_contact_email() -> str:
    """取得 `edgar-pp-cli` 使用的聯絡電子郵件地址。"""
    email = _first_non_empty_env("COMPANY_PP_CONTACT_EMAIL")
    if email:
        return email

    identity = _first_non_empty_env("SEC_EDGAR_IDENTITY")
    if identity:
        for token in identity.split():
            stripped = token.strip("<>()\"'")
            if "@" in stripped:
                return stripped

    logger.warning(
        "未設定 COMPANY_PP_CONTACT_EMAIL 環境變數，將使用預設佔位電子郵件。"
    )
    return _DEFAULT_CONTACT_EMAIL

