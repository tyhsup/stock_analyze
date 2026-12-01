# -*- coding: utf-8 -*-
from django.contrib import admin
from .models import AiQuotaConfig, AiUsageLog, AiAnalysisHistory


@admin.register(AiQuotaConfig)
class AiQuotaConfigAdmin(admin.ModelAdmin):
    list_display = ("tier_name", "daily_request_limit", "daily_token_limit", "daily_budget_usd", "updated_at")


@admin.register(AiUsageLog)
class AiUsageLogAdmin(admin.ModelAdmin):
    list_display = ("created_at", "source_module", "provider", "model_id", "ticker", "total_tokens", "estimated_cost_usd", "success")
    list_filter = ("provider", "source_module", "success", "usage_date")
    search_fields = ("model_id", "ticker")


@admin.register(AiAnalysisHistory)
class AiAnalysisHistoryAdmin(admin.ModelAdmin):
    list_display = ("created_at", "session_key", "model_used", "user_query")
    search_fields = ("user_query", "model_used")
