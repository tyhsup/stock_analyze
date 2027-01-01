# Smart Quantitative Stock Analysis & AI Valuation Decision Platform (StockAIG)

## Overview

StockAIG is an institutional-grade quantitative research, order-flow analytics, and artificial intelligence valuation platform engineered for both the Taiwan (`TWSE` / `TPEx`) and United States (`NYSE` / `NASDAQ`) equity markets. Built on Django 5, MySQL 8, Redis, Celery, and Docker, the system unifies technical engineering indicators, dual-market institutional chip tracking, Monte Carlo & Discounted Cash Flow (DCF) valuation models, deep learning time-series forecasting, and adaptive Large Language Model (LLM) research orchestration.

In financial markets where information is fragmented or obscured by black-box heuristics, StockAIG delivers an explainable, backtested, and security-hardened decision workstation for data-driven investment workflows.

---

## Key System Modules & Features

### 1. Dual-Theme Interactive Quantitative Dashboard (`/`)
* Seamless Light and Dark theme switching with high-contrast visual ergonomics.
* Interactive multi-pane financial charts powered by `ApexCharts.js`: candlestick OHLCV series, multi-period Simple Moving Averages (SMA), Bollinger Bands with volatility squeeze and band-walk regime tags, Relative Strength Index (RSI-14), Moving Average Convergence Divergence (MACD), Hilbert Transform Phasor components (`HT_PHASOR`), and synchronized volume brush controls.
* **5-Dimension Multi-Agent Investment Synthesizer**: Aggregates quantitative signals across Technical/LSTM forecasting, Institutional Order Flow, Bilingual News Sentiment, Fundamental Valuation, and Macroeconomic regimes into an explainable composite score.

### 2. Institutional Chip Tracking, Margin, TDCC & Broker Branch Analytics (`/chips/`)
* **Taiwan Equity Market (`TWSE` Listed & `TPEx` OTC Dual-Track Pipeline)**:
  * **Three Major Institutions Overview**: Daily net buy/sell tracking across Foreign Investors, Investment Trusts, and Proprietary Dealers with dual-table synchronization (`stock_investor_tw` and historical `stock_investor`), 50-date chunked parameterized SQL queries, daily coverage threshold routing, and 300-second JSON-safe Redis caching.
  * **Pure-Python Margin & Short-Selling Sync**: Direct REST ingestion from official TWSE (`MI_MARGN`) and TPEx open endpoints into `stock_margin_balance` with utilization rate computation and multi-day backfill support.
  * **Chip Deconstruction & Divergence Screeners**: Separates Strong Hands (consecutive institutional accumulation paired with retail margin contraction) from Weak Hands / Bull-Trap warnings, and identifies whale absorption during retail margin capitulation.
  * **TDCC Weekly Shareholder Ownership Distribution (`TDCCDistributionManager`)**: Ingests official Taiwan Depository & Clearing Corporation (TDCC) open datasets into `stock_shareholder_distribution` and `stock_tdcc_weekly_summary`, tracking retail tiers (`< 10` and `< 20` lots) versus whale tiers (`>= 400` and `>= 1,000` lots) across multi-week trend windows.
  * **Key Broker Branch Cost Map (`BrokerBranchService`)**: Multi-portal broker branch net buy/sell scraper (`stock_broker_branches`) featuring resilient Big5 decoding (`errors='replace'`), estimated average execution cost comparison against latest close prices, and automated high-concentration day-trading broker alerts.
  * **Industry Money Flow Treemap**: Multi-factor weighted sector capital allocation heatmap and per-industry Top 10 stock rankings.
* **US Equity Market & SEC EDGAR Filings (`/chips/` & `/sec-edgar/`)**:
  * **Institutional Ownership & Money Flow Heatmap**: Per-ticker institutional holder concentration (`stock_investor_us`) and Close Location Value (CLV) weighted US money flow treemaps.
  * **Official SEC EDGAR Integration**: Automated synchronization and visualization of Form 13F quarterly institutional holdings (`sec_13f_holdings` across major asset managers), Form 4 insider transactions, and standardized 10-K / 10-Q XBRL financial concepts.
* **Master Stock Screener (`MasterSelectionService`)**:
  * Supports **Warren Buffett** (Value / Moat), **Peter Lynch** (GARP / PEG), and **William O'Neil** (CANSLIM) strategies across both Taiwan and US equities, powered by vectorized Pivot TTM financial aggregation and non-blocking background metadata enrichment.

### 3. AI Stock Analysis Workstation & Cloud Quota Observatory (`/wiki/`)
* **Natural-Language Intent & Entity Resolution (`StockResolver`)**: Parses free-form investment prompts to extract Taiwan and US stock tickers, company aliases, and requested analytical dimensions while enforcing Unicode NFKC normalization and prompt-injection sanitization.
* **Multi-Source Context Aggregation (`StockDataAggregator`)**: Dynamically compiles real-time technical indicators, financial statements, institutional chip flows, news sentiment, and valuation outputs, with optional background freshness triggers for stale data.
* **Adaptive LLM Routing & Quota Governance (`StockAIAnalyzer` & `UsageTracker`)**:
  * Dynamically discovers available Google Gemini cloud models and local Ollama (`gemma4`) models via `AdaptiveModelRegistry`.
  * Real-time **Cloud Usage & Budget Gauge** tracking daily requests (RPD), token consumption (input / output / thinking), per-minute rate limits (RPM / TPM), and estimated daily USD spend, automatically stepping down to lightweight cloud or local GPU models when quota thresholds are approached.

### 4. Blended Fair Value Valuation Engine (`/valuation/`)
* Combines fundamental Discounted Cash Flow (DCF) projections with relative valuation multiples (`PE`, `PB`, `EV/EBITDA`, `Graham Value`) and dedicated ETF NAV/discount-premium valuation templates to derive balanced intrinsic value ranges.
* Enforces exact ordinary share-capital prioritization (`普通股股本 > 股本合計`, filtering out `預收股本`, treasury shares, and cancellation counts) and componentized interest-bearing debt aggregation (including full-width/half-width lease liabilities) across `WACCCalculator` and `FinancialDataLoader`.
* Integrates market-aware dynamic Risk-Free Rates (`1.75%` TW baseline; dynamic `macro_data_us.US_10Y_BOND` for US with `4.2%` fallback), synchronized WACC floors across `IterativeDCFSolver` and `WACCGuardrail`, contiguous-quarter TTM annualization, exact `(year, quarter)` YoY growth alignment, non-destructive US `SecFinancialXbrl` supplementation, gap-aware 12-quarter MOPS backfill (`ensure_data_freshness_sync` with 24h Redis `fin_nodata` negative caching and non-blocking 45s watch-screen timeout), Monte Carlo distributions, 2D sensitivity matrices, and auditable assumption version history (`ValuationAssumptionHistory`).

### 5. Macroeconomic Observatory (`/macro/`)
* Symmetrical macroeconomic dashboard covering Taiwan and the United States across three institutional asset-allocation pillars:
  * **Liquidity & Money Supply**: M1B / M2 YoY and Central Bank reserve money (`EF01M01`) growth dynamics.
  * **Real Output & Inflation Trajectory**: Live DGBAS (`www.stat.gov.tw`) quarterly Taiwan GDP YoY (`TW_GDP_YOY`) ingestion with automatic revision calibration on every sync, plus headline CPI and Core CPI YoY trends.
  * **Monetary Policy & Yield Spreads**: Central Bank discount rate (`EG2AM01`), overnight rate, US Federal Funds Rate, US 10Y Treasury yield (`US_10Y_BOND`), 10Y-2Y Treasury yield curve spread, and Taiwan foreign exchange reserves relative to benchmark equity indices, all fetched via `safe_http_get` with explicit `(5, 20)` timeouts and per-indicator exception isolation.

### 6. Self-Healing Task Scheduler & Timezone-Aligned Automation (`/scheduler/`)
* Unified `Asia/Taipei` timezone orchestration across Celery Beat, Celery Workers, and the integrated `Gemini_task` self-healing scheduler (`SelfHealingScheduler`), featuring per-task (`breaker_key` / `task_type`) thread-safe `CircuitBreaker` isolation so external source outages (e.g., US FRED vs. TW CBC/DGBAS) never cascade across unrelated scheduled jobs.
* Automated recurring pipelines for post-market Taiwan institutional chips and margin balances, weekly TDCC shareholder distribution sync, weekly US SEC 13F institutional filings sync, daily TW/US macroeconomic updates, bilingual financial news scraping, non-blocking single-ticker historical MOPS financial backfill, and market-wide batch valuation updates.

---

## Advanced Quantitative & AI Architecture (Phases 0-3)

To elevate the platform from standard indicator plotting to production-grade quantitative research, the system incorporates four structural layers:

### 1. Data Foundation & Governance (`Phase 0`)
* **Cross-Market Trading Calendar Governance (`TradingCalendarService`)**: Implements `dim_trading_calendar` spanning Taiwan and US exchanges. Handles Eastern Daylight Time (EDT) and Eastern Standard Time (EST) transitions, enforces strict market close cut-offs (13:30 for TW, 16:00 for US), and rolls post-market announcements to the subsequent trading day ($T+1$) to eliminate lookahead bias.
* **Hierarchical Authority-Weighted Sentiment Aggregator (`WeightedSentimentAggregator`)**: Replaces simple arithmetic averaging with source-tier authority weighting (CNBC / Reuters: 0.90, CNYES / MoneyDJ: 0.70, Community Forums: 0.30) combined with exponential time decay $w = \exp(-0.1 \cdot \Delta t)$.

### 2. Validation & Backtesting Framework (`Phase 1`)
* **Walk-Forward Backtesting Engine (`WalkForwardBacktester`)**: Out-of-sample rolling validation framework using a 252-day training window (1 trading year) and a 21-day test window (1 trading month). Enforces a mandatory $T+1$ execution delay (`shift(1)`) and incorporates a 10 bps (0.0010) unilateral transaction friction cost.
* **Feature Normalization Parameter Isolation (`PriceLSTMFeatureExtractor`)**: Enforces strict separation between training (`fit_mode=True`) and testing (`fit_mode=False`) datasets so test windows transform strictly via training-fitted scalers, preventing mean and variance leakage.
* **Metric Persistence**: Logs Sharpe Ratio, Sortino Ratio (with zero-division defense), Maximum Drawdown, Win Rate, and Profit/Loss Ratio into `backtest_results`.

### 3. Model Upgrades & Explainability (`Phase 2`)
* **Unified Bilingual Sentiment Analyzer (`UnifiedSentimentAnalyzer`)**: Routes Traditional Chinese text to `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` and English text to `ProsusAI/finbert` using a calibrated neutral threshold of `0.60`.
* **SHAP Feature Attribution & Layout Protection (`ModelExplainer`)**: Generates Shapley additive feature attributions sanitized via `RobustSHAPEncoder` (`NaN` / `Inf` safe), restricting front-end display to Top-K features and aggregating residuals into `others_shap_value` to prevent UI occlusion.
* **NLP A/B Benchmark Evaluation (`NLPMultiModelABTester`)**: Achieves a 4.17x inference speedup (75.79 ms/sample vs. 315.93 ms/sample) with explicit memory and GPU cache reclamation.

### 4. Dynamic System & Temporal Continuity (`Phase 3`)
* **Dynamic Model Selector & Router (`DynamicModelSelector`)**: Dynamically switches between time-series LSTM and `RandomForestClassifier` based on rolling 60-day Out-of-Sample (OOS) directional hit rates, backed by 300-second TTL caching and double-fallback resilience.
* **Feature Shaper (`FeatureShaper`)**: Adapts inputs between 3D temporal tensors `(samples, time_steps, features)` for LSTM and 2D arrays `(samples, features)` for Random Forest.
* **Exponential Time Decay Forward-Fill (`SentimentTimeDecay`)**: Applies continuous exponential decay $V_t = V_{t-1} \cdot \exp(-0.1 \cdot \Delta t)$ across non-trading days with extreme gap underflow zeroing ($\Delta t > 100$).
* **Model Registry Table (`model_registry`)**: Tracks model versions, active routing states, and rolling accuracy metrics via parameterized MySQL `ON DUPLICATE KEY UPDATE` statements.

---

## Security & Data Governance

* **Secret & Credential Isolation**: All database credentials, Django `SECRET_KEY`, SEC EDGAR user-agent identities, and third-party API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `Finnhub_API_Key`) are loaded strictly from git-ignored `.env` files (see `demo/.env.example`).
* **Header-Only API Key Transport**: Cloud LLM requests transmit credentials exclusively via the `x-goog-api-key` HTTP header rather than URL query parameters, preventing key exposure in reverse-proxy logs and exception tracebacks.
* **CSRF, Session & Rate-Limit Defense**: State-changing endpoints (`/wiki/api/*`, `/chips/api/refresh/*`) enforce Django `CSRF + Session` verification (with optional `AI_ACCESS_PASSCODE` session lock), immediate client-side button locking, server-side 5-to-10-minute cooldown rate limits (`HTTP 429`), and Redis distributed task locks.
* **SQL Injection, SSRF & Serialization Safety**: All database queries enforce SQLAlchemy parameterized bindings (`text(...)` and `bindparam(..., expanding=True)`), external HTTP requests traverse `safe_http_get` (`certifi` TLS verification, `ALLOWED_EXTERNAL_HOSTS` SSRF allowlist, and explicit connect/read timeouts), and recursive JSON sanitizers (`json_safe_value` / `allow_nan=False`) eliminate `Decimal`, `NumPy`, `NaN`, and `Infinity` serialization failures.

---

## Technology Stack

* **Backend & Task Queue**: Python 3.11+, Django 5.1, Gunicorn, Celery 5.4, Redis 7
* **Frontend**: HTML5, JavaScript (ES6+), Bootstrap 5, HTMX, ApexCharts.js, Plotly.js
* **Database**: MySQL 8.0+, SQLAlchemy 2.x, `mysql-connector-python` / `PyMySQL` connection pooling
* **Quantitative, ML & NLP**: Pandas (vectorized Pivot & time-series), NumPy, Scikit-learn, SHAP, TensorFlow / PyTorch, HuggingFace Transformers (`Erlangshen-Roberta`, `FinBERT`)
* **LLM & External Data Integrations**: Google Gemini REST API (`v1beta`), local Ollama (`gemma4`), `yfinance`, Taiwan Central Bank (`cpx.cbc.gov.tw`), Taiwan DGBAS (`www.stat.gov.tw`), MOPS (`mops.twse.com.tw` via Playwright), TWSE / TPEx / TDCC Open Data REST APIs, SEC EDGAR REST / XBRL APIs, FRED API
* **Containerization**: Docker, Docker Compose (`docker-compose.yml` for development, `docker-compose.prod.yml` with Nginx reverse proxy for production)

---

## Core Database Schema

* `stocks_tw` / `stocks_us` / `stock_table_tw` / `stock_metadata`: Equity listing metadata, market classification (`sii` / `otc`), and sector taxonomy.
* `stock_cost` / `stock_cost_us`: Daily historical OHLCV price and volume series (`DECIMAL(18, 4)` monetary precision).
* `stock_investor_tw` / `stock_investor` / `stock_investor_us`: Taiwan listed & OTC institutional net buy/sell records and US institutional ownership breakdowns.
* `stock_margin_balance`: Daily Taiwan margin purchase/redemption, short sale/covering, balances, and utilization rates.
* `stock_shareholder_distribution` / `stock_tdcc_weekly_summary`: Raw 15-tier TDCC holding records and pre-aggregated retail vs. whale ownership ratios.
* `stock_broker_branches`: Key broker branch buy/sell volumes, net lots, average execution cost estimates, and broker style classifications.
* `sec_13f_holdings` / `sec_financial_xbrl`: Quarterly institutional 13F portfolios, Form 4 insider trades, and standardized XBRL financial facts.
* `financial_raw_tw` / `financial_raw_us` / `stock_metrics` / `stock_monthly_revenue`: Quarterly and annual financial statement items (with strict US QTD deduplication), valuation multiples, and Taiwan monthly revenue series.
* `master_selection` / `valuation_assumption_history` / `valuation_*`: Ranked Buffett, Lynch, and O'Neil stock selections and auditable SCD Type 2 DCF valuation assumption histories with guardrail flags.
* `llm_wiki_*`: Cloud/local AI token usage logs, daily cost tracking, and analysis session records.
* `macro_data_tw` / `macro_data_us` / `dim_trading_calendar` / `backtest_results` / `model_registry`: Macroeconomic series, exchange calendars, walk-forward backtest metrics, and dynamic ML routing states.

---

## Installation & Deployment Guide

### Option A: Docker Compose Deployment (Recommended)

1. **Clone the Repository**
   ```bash
   git clone https://github.com/tyhsup/stock_analyze.git
   cd stock_analyze/demo
   ```

2. **Configure Environment Variables**
   Copy the template and populate your local MySQL credentials, strong `SECRET_KEY`, `SEC_EDGAR_IDENTITY`, and API keys:
   ```bash
   cp .env.example .env
   ```

3. **Launch Web, Redis, Celery Worker & Celery Beat Containers**
   ```bash
   docker compose up -d --build
   ```
   Access the platform at `http://127.0.0.1:8000/` (Main Dashboard), `http://127.0.0.1:8000/chips/` (Institutional Chips), `http://127.0.0.1:8000/wiki/` (AI Stock Analysis), and `http://127.0.0.1:8000/scheduler/` (Task Scheduler).

### Option B: Local Python Virtual Environment Setup

1. **Prerequisites**
   * Python 3.11+
   * MySQL Server 8.0+ (create database `stock_tw_analyse` with `utf8mb4_unicode_ci`)
   * Redis Server 7.0+ (optional for distributed locks and Celery Beat schedules)

2. **Install Dependencies & Configure `.env`**
   ```bash
   pip install -r requirements.txt
   cp demo/.env.example demo/.env
   ```

3. **Apply Database Migrations & Start Server**
   ```bash
   cd demo
   python manage.py migrate
   python manage.py runserver
   ```

---

## Quality Assurance & Verification

The platform enforces automated unit, security, and browser end-to-end verification across all subsystems:

1. **Institutional Chips & AI Workstation Security / Defensive Suite (`21 tests`)**:
   ```bash
   cd demo
   python manage.py test institutional_chips llm_wiki --verbosity=2
   ```
   * **Chips Pipeline & Resilience (`institutional_chips/tests.py`)**: Verifies 50-date chunked SQLAlchemy `expanding=True` queries across 120-to-500-day horizons, `>= 1,200` daily coverage smart table routing, intraday empty-payload & headless-container Selenium fallback guards, Big5 corrupt-byte decoding (`errors='replace'`), `.TW` / `.TWO` market resolution (`stocks_tw`), 15-second transitional Redis locks with cache invalidation, strict `allow_nan=False` JSON sanitization, CSRF + 5-minute cooldown enforcement, and background `yfinance` thread timeout safety.
   * **AI Workstation & Quota Security (`llm_wiki/tests.py`)**: Verifies removal of legacy file-write endpoints, passcode & session unlock flows, CSRF enforcement, `x-goog-api-key` header-only authentication, NFKC prompt sanitization, bilingual alias resolution, and RPD / budget threshold tracking.

2. **Valuation, Macroeconomic & Pipeline Resilience Suites (`53 Django tests` + `47 unittest tests`)**:
   ```bash
   cd demo
   python manage.py check
   python manage.py test valuation.tests market_data.tests institutional_chips.tests llm_wiki.tests --keepdb
   python -m unittest stock_Django.tests.test_financial_pipeline_repairs stock_Django.tests.test_scheduler_and_list_pipeline stock_Django.tests.test_fundamental_scheduler_and_docker_opt stock_Django.tests.test_security_and_data_repairs -v
   ```
   * **Valuation, WACC & Macroeconomic Regression (`valuation.tests`, `market_data.tests`)**: Verifies `2368.TW` ordinary share-capital prioritization over `預收股本`, componentized interest-bearing debt sums, market-specific `rf` + `IterativeDCFSolver` / `WACCGuardrail` floor alignment, contiguous TTM & YoY growth guards, isolated CBC indicator parsing (`EF01M01` / `EG2AM01`), and DGBAS `TW_GDP_YOY` BOM/`NFKC` parsing with automatic revision calibration.
   * **Quantitative Phases 0-3 & Pipeline Resilience (`stock_Django/tests/`)**: Covers trading calendar timezone boundaries (`Phase 0`), walk-forward scaler isolation and $T+1$ friction costs (`Phase 1`), bilingual sentiment calibration and `RobustSHAPEncoder` bounds (`Phase 2`), dynamic LSTM/RandomForest OOS routing (`Phase 3`), gap-aware MOPS historical backfill with `fin_nodata` cooldowns, and per-task `SelfHealingScheduler` `CircuitBreaker` isolation.
