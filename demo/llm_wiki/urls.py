# -*- coding: utf-8 -*-
from django.urls import path
from . import views

urlpatterns = [
    path("", views.wiki_home, name="wiki_home"),
    path("ai-analysis/", views.wiki_home, name="ai_analysis_home"),
    path("api/session/unlock/", views.api_session_unlock, name="ai_session_unlock"),
    path("api/resolve/", views.api_resolve, name="ai_resolve"),
    path("api/analyze/", views.api_analyze, name="ai_analyze"),
    path("api/refresh-status/<str:ticker>/", views.api_refresh_status, name="ai_refresh_status"),
    path("api/usage/", views.api_usage, name="ai_usage"),
    path("api/usage/config/", views.api_usage_config, name="ai_usage_config"),
    path("api/history/clear/", views.api_history_clear, name="ai_history_clear"),
]
