# -*- coding: utf-8 -*-
"""
AI 股票分析平台資料模型 (AI Stock Analysis & Global Usage Metering Models)
提供全域 AI 模型用量審計、付費層級配額上限設定與單使用者分析歷史紀錄。
"""

from decimal import Decimal
from django.db import models
from django.core.serializers.json import DjangoJSONEncoder


class AiQuotaConfig(models.Model):
    """
    全域 AI 付費帳戶配額上限配置表（單例配置）。
    預設對應 Google Gemini API Paid Tier 1 基準，並支援由環境變數或前端儀表動態調校。
    """
    tier_name = models.CharField(max_length=50, default="Paid Tier 1")
    daily_request_limit = models.PositiveIntegerField(default=1500, help_text="每日雲端請求上限 (RPD)")
    daily_token_limit = models.BigIntegerField(default=5000000, help_text="每日雲端總 Token 上限 (TPD)")
    rpm_limit = models.PositiveIntegerField(default=60, help_text="每分鐘請求上限 (RPM)")
    tpm_limit = models.BigIntegerField(default=1000000, help_text="每分鐘 Token 上限 (TPM)")
    daily_budget_usd = models.DecimalField(
        max_digits=10,
        decimal_places=4,
        default=Decimal("5.0000"),
        help_text="每日預估花費上限 (USD)",
    )
    warning_pct = models.PositiveSmallIntegerField(default=80, help_text="黃燈警戒閾值百分比")
    degrade_pct = models.PositiveSmallIntegerField(default=95, help_text="自動降級至輕量模型閾值百分比")
    hard_stop_pct = models.PositiveSmallIntegerField(default=100, help_text="硬阻斷雲端請求閾值百分比")
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "ai_quota_config"
        verbose_name = "AI 配額設定"
        verbose_name_plural = "AI 配額設定"

    def __str__(self) -> str:
        return f"{self.tier_name} (RPD={self.daily_request_limit}, TPD={self.daily_token_limit})"


class AiUsageLog(models.Model):
    """
    全系統 LLM API 呼叫與 Token 消耗明細帳本。
    記錄 ai_analysis、advisor、news、orchestrator 與 scheduler 等所有模組呼叫紀錄。
    """
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    usage_date = models.DateField(db_index=True)
    source_module = models.CharField(max_length=40, db_index=True, default="ai_analysis")
    provider = models.CharField(max_length=20, db_index=True, default="gemini")
    model_id = models.CharField(max_length=80, db_index=True)
    task_type = models.CharField(max_length=20, default="reasoning")
    ticker = models.CharField(max_length=32, blank=True, default="")
    prompt_tokens = models.PositiveIntegerField(default=0)
    candidates_tokens = models.PositiveIntegerField(default=0)
    thoughts_tokens = models.PositiveIntegerField(default=0)
    total_tokens = models.PositiveIntegerField(default=0)
    estimated_cost_usd = models.DecimalField(
        max_digits=12,
        decimal_places=6,
        default=Decimal("0.000000"),
    )
    latency_ms = models.PositiveIntegerField(default=0)
    success = models.BooleanField(default=True, db_index=True)
    error_code = models.CharField(max_length=64, blank=True, default="")

    class Meta:
        db_table = "ai_usage_log"
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["usage_date", "provider"]),
            models.Index(fields=["usage_date", "model_id"]),
        ]
        verbose_name = "AI 用量明細"
        verbose_name_plural = "AI 用量明細"

    def __str__(self) -> str:
        return f"[{self.usage_date}] {self.provider}:{self.model_id} ({self.total_tokens} tokens)"


class AiAnalysisHistory(models.Model):
    """
    單使用者本機 Session 的 AI 股票分析歷史紀錄，確保重新測試前可獨立清除或回溯。
    """
    session_key = models.CharField(max_length=64, db_index=True)
    user_query = models.TextField()
    resolved_symbols = models.JSONField(default=list, encoder=DjangoJSONEncoder)
    tasks = models.JSONField(default=list, encoder=DjangoJSONEncoder)
    model_used = models.CharField(max_length=80, blank=True, default="")
    usage_summary = models.JSONField(default=dict, encoder=DjangoJSONEncoder)
    report_markdown = models.TextField(blank=True, default="")
    structured_data = models.JSONField(default=dict, encoder=DjangoJSONEncoder)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        db_table = "ai_analysis_history"
        ordering = ["-created_at"]
        verbose_name = "AI 分析紀錄"
        verbose_name_plural = "AI 分析紀錄"

    def __str__(self) -> str:
        return f"Session({self.session_key[:8]}) - {self.user_query[:30]}"
