/**
 * AI 股票智能分析工作台前端控制器
 * 嚴格落實零 innerHTML XSS 渲染、CSRF Cookie Header 驗證、Session 授權檢查與即時用量儀表更新。
 */
(function () {
    "use strict";

    let priceChartInstance = null;
    let usageChartInstance = null;
    let refreshPollTimer = null;

    function getCookie(name) {
        const value = `; ${document.cookie}`;
        const parts = value.split(`; ${name}=`);
        if (parts.length === 2) {
            return parts.pop().split(";").shift();
        }
        return "";
    }

    function getCsrfToken() {
        const cookieToken = getCookie("csrftoken");
        if (cookieToken) return cookieToken;
        const holder = document.getElementById("csrf-token-holder");
        return holder ? holder.value : "";
    }

    async function apiFetch(url, options = {}) {
        const opts = Object.assign({ credentials: "same-origin" }, options);
        const headers = Object.assign({}, opts.headers || {});
        if ((opts.method || "GET").toUpperCase() !== "GET") {
            headers["Content-Type"] = "application/json";
            headers["X-CSRFToken"] = getCsrfToken();
        }
        opts.headers = headers;

        const resp = await fetch(url, opts);
        let payload = {};
        try {
            payload = await resp.json();
        } catch (err) {
            payload = { status: "error", error: `伺服器回傳格式異常 (HTTP ${resp.status})` };
        }
        if (resp.status === 401) {
            const lockPanel = document.getElementById("session-lock-panel");
            const mainPanel = document.getElementById("ai-main-panel");
            if (lockPanel && mainPanel) {
                lockPanel.classList.remove("d-none");
                mainPanel.classList.add("d-none");
            }
        }
        return { ok: resp.ok, status: resp.status, data: payload };
    }

    function clearEl(el) {
        while (el && el.firstChild) {
            el.removeChild(el.firstChild);
        }
    }

    function createEl(tag, className, text) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        if (text !== undefined && text !== null) el.textContent = String(text);
        return el;
    }

    function formatCompactNum(num) {
        const val = Number(num || 0);
        if (Math.abs(val) >= 1e9) return `${(val / 1e9).toFixed(2)}B`;
        if (Math.abs(val) >= 1e6) return `${(val / 1e6).toFixed(2)}M`;
        if (Math.abs(val) >= 1e3) return `${(val / 1e3).toFixed(1)}K`;
        return String(val);
    }

    /**
     * 純 DOM 安全 Markdown 渲染器：僅建立安全白名單元素，絕不使用 innerHTML，徹底杜絕 XSS。
     */
    function appendInlineNodes(parent, text) {
        const str = String(text || "");
        const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
        let lastIdx = 0;
        let match;
        while ((match = tokenRegex.exec(str)) !== null) {
            if (match.index > lastIdx) {
                parent.appendChild(document.createTextNode(str.slice(lastIdx, match.index)));
            }
            const token = match[0];
            if (token.startsWith("**") && token.endsWith("**")) {
                parent.appendChild(createEl("strong", "", token.slice(2, -2)));
            } else if (token.startsWith("`") && token.endsWith("`")) {
                parent.appendChild(createEl("code", "", token.slice(1, -1)));
            }
            lastIdx = tokenRegex.lastIndex;
        }
        if (lastIdx < str.length) {
            parent.appendChild(document.createTextNode(str.slice(lastIdx)));
        }
    }

    function renderSafeMarkdown(container, markdownText) {
        clearEl(container);
        const lines = String(markdownText || "").replace(/\r\n/g, "\n").split("\n");
        let listEl = null;
        let listType = null;

        function flushList() {
            if (listEl) {
                container.appendChild(listEl);
                listEl = null;
                listType = null;
            }
        }

        for (let i = 0; i < lines.length; i++) {
            const raw = lines[i];
            const trimmed = raw.trim();

            if (!trimmed) {
                flushList();
                continue;
            }

            if (trimmed.startsWith("### ")) {
                flushList();
                const h = createEl("h4", "text-primary");
                appendInlineNodes(h, trimmed.slice(4));
                container.appendChild(h);
                continue;
            }
            if (trimmed.startsWith("## ")) {
                flushList();
                const h = createEl("h3", "border-bottom pb-1");
                appendInlineNodes(h, trimmed.slice(3));
                container.appendChild(h);
                continue;
            }
            if (trimmed.startsWith("# ")) {
                flushList();
                const h = createEl("h2", "");
                appendInlineNodes(h, trimmed.slice(2));
                container.appendChild(h);
                continue;
            }

            if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
                if (listType !== "ul") {
                    flushList();
                    listEl = document.createElement("ul");
                    listType = "ul";
                }
                const li = document.createElement("li");
                appendInlineNodes(li, trimmed.slice(2));
                listEl.appendChild(li);
                continue;
            }

            const numMatch = trimmed.match(/^\d+\.\s+(.*)$/);
            if (numMatch) {
                if (listType !== "ol") {
                    flushList();
                    listEl = document.createElement("ol");
                    listType = "ol";
                }
                const li = document.createElement("li");
                appendInlineNodes(li, numMatch[1]);
                listEl.appendChild(li);
                continue;
            }

            flushList();
            const p = document.createElement("p");
            appendInlineNodes(p, trimmed);
            container.appendChild(p);
        }
        flushList();
    }

    function setBarColor(barEl, pct) {
        barEl.classList.remove("bg-success", "bg-primary", "bg-info", "bg-warning", "bg-danger");
        if (pct >= 95) {
            barEl.classList.add("bg-danger");
        } else if (pct >= 80) {
            barEl.classList.add("bg-warning");
        } else {
            barEl.classList.add("bg-success");
        }
    }

    function renderUsageMetrics(metrics) {
        if (!metrics || !metrics.today || !metrics.limits) return;

        const today = metrics.today;
        const limits = metrics.limits;
        const models = metrics.models || {};

        const tierBadge = document.getElementById("gauge-tier-badge");
        const statusBadge = document.getElementById("gauge-status-badge");
        const modelBadge = document.getElementById("gauge-primary-model");

        if (tierBadge) tierBadge.textContent = metrics.tier_name || "Paid Tier 1";
        if (modelBadge) {
            const primaryName = models.primary_reasoning_display || models.primary_reasoning || "Gemini";
            modelBadge.textContent = `主力模型：${primaryName}`;
        }

        if (statusBadge) {
            statusBadge.classList.remove("bg-success", "bg-warning", "bg-danger", "text-dark");
            const st = metrics.status || "ok";
            if (st === "blocked") {
                statusBadge.classList.add("bg-danger");
                statusBadge.textContent = "雲端配額保護中 (Local Fallback)";
            } else if (st === "degrade_to_fast") {
                statusBadge.classList.add("bg-warning", "text-dark");
                statusBadge.textContent = "自動省額降級 (Flash)";
            } else if (st === "warning") {
                statusBadge.classList.add("bg-warning", "text-dark");
                statusBadge.textContent = "用量警戒";
            } else {
                statusBadge.classList.add("bg-success");
                statusBadge.textContent = "用量正常";
            }
        }

        const rpdPct = Math.min(100, Number(today.rpd_pct || 0));
        const tpdPct = Math.min(100, Number(today.tpd_pct || 0));
        const rpmPct = Math.min(100, Number(today.rpm_pct || 0));
        const budgetPct = Math.min(100, Number(today.budget_pct || 0));

        document.getElementById("gauge-rpd-text").textContent = `${today.requests} / ${limits.daily_request_limit}`;
        document.getElementById("gauge-rpd-pct").textContent = `使用率：${Number(today.rpd_pct || 0).toFixed(2)}%`;
        const rpdBar = document.getElementById("gauge-rpd-bar");
        rpdBar.style.width = `${rpdPct}%`;
        setBarColor(rpdBar, rpdPct);

        document.getElementById("gauge-tpd-text").textContent = `${formatCompactNum(today.total_tokens)} / ${formatCompactNum(limits.daily_token_limit)}`;
        document.getElementById("gauge-token-breakdown").textContent =
            `輸入 ${formatCompactNum(today.prompt_tokens)} / 輸出 ${formatCompactNum(today.candidates_tokens)} / 思考 ${formatCompactNum(today.thoughts_tokens)}`;
        const tpdBar = document.getElementById("gauge-tpd-bar");
        tpdBar.style.width = `${tpdPct}%`;
        setBarColor(tpdBar, tpdPct);

        document.getElementById("gauge-rpm-text").textContent = `${today.rpm} / ${limits.rpm_limit}`;
        document.getElementById("gauge-tpm-text").textContent = `TPM：${formatCompactNum(today.tpm)} / ${formatCompactNum(limits.tpm_limit)}`;
        const rpmBar = document.getElementById("gauge-rpm-bar");
        rpmBar.style.width = `${rpmPct}%`;
        setBarColor(rpmBar, rpmPct);

        document.getElementById("gauge-budget-text").textContent = `$${Number(today.cost_usd || 0).toFixed(4)} / $${Number(limits.daily_budget_usd || 0).toFixed(2)}`;
        document.getElementById("gauge-status-msg").textContent = metrics.status_message || "用量正常";
        const budgetBar = document.getElementById("gauge-budget-bar");
        budgetBar.style.width = `${budgetPct}%`;
        setBarColor(budgetBar, budgetPct);

        // 預填設定 Modal
        document.getElementById("cfg-tier-name").value = metrics.tier_name || "Paid Tier 1";
        document.getElementById("cfg-rpd").value = limits.daily_request_limit || 1500;
        document.getElementById("cfg-tpd").value = limits.daily_token_limit || 5000000;
        document.getElementById("cfg-rpm").value = limits.rpm_limit || 60;
        document.getElementById("cfg-tpm").value = limits.tpm_limit || 1000000;
        document.getElementById("cfg-budget").value = limits.daily_budget_usd || 5.0;
        document.getElementById("cfg-degrade-pct").value = limits.degrade_pct || 95;

        // 渲染今日模型與模組分佈
        const listEl = document.getElementById("usage-model-list");
        if (listEl) {
            clearEl(listEl);
            const mRows = metrics.model_breakdown || [];
            if (mRows.length === 0) {
                listEl.appendChild(createEl("div", "text-muted", "今日尚無模型呼叫紀錄"));
            } else {
                mRows.forEach((row) => {
                    const item = createEl("div", "d-flex justify-content-between border-bottom py-1");
                    item.appendChild(createEl("span", "fw-semibold", `${row.provider}:${row.model_id}`));
                    item.appendChild(createEl("span", "text-muted", `${row.calls} 次 / ${formatCompactNum(row.tokens)} tok`));
                    listEl.appendChild(item);
                });
            }
            const cloudList = models.available_cloud_models || [];
            if (cloudList.length > 0) {
                listEl.appendChild(createEl("div", "fw-semibold mt-3 mb-1 text-primary", "線上探索可用雲端模型順位"));
                cloudList.slice(0, 5).forEach((m, idx) => {
                    listEl.appendChild(createEl("div", "text-muted", `${idx + 1}. ${m.model_id}`));
                });
            }
        }

        // 渲染 7 日用量趨勢圖
        const chartContainer = document.getElementById("usage-trend-chart");
        if (chartContainer && typeof ApexCharts !== "undefined" && Array.isArray(metrics.trend_7d)) {
            const dates = metrics.trend_7d.map((d) => d.date);
            const tokens = metrics.trend_7d.map((d) => d.tokens);
            const calls = metrics.trend_7d.map((d) => d.calls);
            if (usageChartInstance) {
                usageChartInstance.destroy();
            }
            usageChartInstance = new ApexCharts(chartContainer, {
                chart: { type: "bar", height: 240, toolbar: { show: false } },
                series: [
                    { name: "Tokens", type: "column", data: tokens },
                    { name: "請求次數", type: "line", data: calls },
                ],
                colors: ["#0d6efd", "#fd7e14"],
                xaxis: { categories: dates },
                yaxis: [
                    { title: { text: "Tokens" } },
                    { opposite: true, title: { text: "Calls" } },
                ],
                stroke: { width: [0, 3] },
            });
            usageChartInstance.render();
        }
    }

    function showAlert(type, message) {
        const box = document.getElementById("analysis-alert-box");
        if (!box) return;
        box.className = `alert alert-${type} mt-3 mb-0`;
        box.textContent = message;
        box.classList.remove("d-none");
    }

    function hideAlert() {
        const box = document.getElementById("analysis-alert-box");
        if (box) box.classList.add("d-none");
    }

    function renderResolvedContext(resolved, freshness) {
        const card = document.getElementById("resolved-context-card");
        const body = document.getElementById("resolved-context-body");
        if (!card || !body || !resolved) return;

        clearEl(body);
        card.classList.remove("d-none");

        body.appendChild(createEl("div", "fw-semibold mb-1", `任務理解：${resolved.task_summary || "綜合分析"}`));
        body.appendChild(createEl("div", "text-muted mb-2", `意圖解析模型：${resolved.resolver_model || "Local"}`));

        const targets = resolved.targets || [];
        if (targets.length > 0) {
            const wrap = createEl("div", "d-flex flex-wrap gap-1 mb-2");
            targets.forEach((t) => {
                wrap.appendChild(createEl("span", "badge bg-primary", `${t.name} (${t.valuation_symbol})`));
            });
            body.appendChild(wrap);
        }

        const tasks = resolved.tasks || [];
        if (tasks.length > 0) {
            const taskWrap = createEl("div", "d-flex flex-wrap gap-1 mb-2");
            tasks.forEach((tk) => {
                taskWrap.appendChild(createEl("span", "badge bg-secondary", tk));
            });
            body.appendChild(taskWrap);
        }

        if (freshness) {
            body.appendChild(createEl("div", "text-muted", `股價最新日期：${freshness.price_last_date || "無資料"}`));
            body.appendChild(createEl("div", "text-muted", `新聞最新日期：${freshness.news_last_date || "無資料"}`));
        }
    }

    function renderPriceTab(priceData, target) {
        const grid = document.getElementById("price-summary-grid");
        const chartDiv = document.getElementById("price-trend-chart");
        clearEl(grid);
        clearEl(chartDiv);

        if (!priceData || !priceData.close) {
            grid.appendChild(createEl("div", "col-12 text-muted", "資料庫目前尚無此標的之歷史股價數據。"));
            return;
        }

        const cards = [
            ["最新收盤價", `${priceData.close} (${priceData.latest_date || "--"})`],
            ["日漲跌幅", `${priceData.pct_change_1d}%`],
            ["5 日 / 20 日漲跌", `${priceData.pct_change_5d}% / ${priceData.pct_change_20d}%`],
            ["均線排列", priceData.ma_alignment || "N/A"],
            ["RSI(14)", `${(priceData.rsi || {}).rsi_value || "N/A"} (${(priceData.rsi || {}).rsi_zone || "--"})`],
            ["MACD 狀態", `${(priceData.macd || {}).macd_zone || "N/A"} / ${(priceData.macd || {}).hist_state || "--"}`],
        ];
        cards.forEach(([label, val]) => {
            const col = createEl("div", "col-md-4");
            const box = createEl("div", "p-2 border rounded");
            box.appendChild(createEl("div", "small text-muted", label));
            box.appendChild(createEl("div", "fw-bold", val));
            col.appendChild(box);
            grid.appendChild(col);
        });

        const series = priceData.series || [];
        if (series.length > 0 && typeof ApexCharts !== "undefined") {
            if (priceChartInstance) {
                priceChartInstance.destroy();
            }
            priceChartInstance = new ApexCharts(chartDiv, {
                chart: { type: "area", height: 260, toolbar: { show: false } },
                series: [{ name: `${target.symbol} 收盤價`, data: series.map((s) => s.close) }],
                xaxis: { categories: series.map((s) => s.date), tickAmount: 6 },
                dataLabels: { enabled: false },
                colors: ["#0d6efd"],
                stroke: { curve: "smooth", width: 2 },
                fill: { type: "gradient", gradient: { opacityFrom: 0.35, opacityTo: 0.05 } },
            });
            priceChartInstance.render();
        }
    }

    function renderNewsTab(newsData) {
        const barDiv = document.getElementById("news-sentiment-bar");
        const listDiv = document.getElementById("news-items-list");
        clearEl(barDiv);
        clearEl(listDiv);

        if (!newsData || !newsData.total) {
            barDiv.appendChild(createEl("div", "text-muted", "尚無快取新聞資料，若已啟用自動更新可稍候重新檢視。"));
            return;
        }

        barDiv.appendChild(
            createEl(
                "div",
                "fw-semibold mb-1",
                `近 ${newsData.total} 則新聞情緒：${newsData.sentiment_label}（正面 ${newsData.positive} / 負面 ${newsData.negative} / 中性 ${newsData.neutral}，得分 ${newsData.sentiment_score}/100）`
            )
        );

        (newsData.items || []).forEach((item) => {
            const row = createEl("div", "list-group-item px-0");
            const header = createEl("div", "d-flex justify-content-between align-items-start gap-2");
            const titleWrap = createEl("div", "fw-semibold");

            if (item.link) {
                const a = createEl("a", "text-decoration-none", item.title);
                a.href = item.link;
                a.target = "_blank";
                a.rel = "noopener noreferrer";
                titleWrap.appendChild(a);
            } else {
                titleWrap.textContent = item.title;
            }

            const badgeColor =
                item.sentiment === "正面" ? "bg-success" : item.sentiment === "負面" ? "bg-danger" : "bg-secondary";
            const badge = createEl("span", `badge ${badgeColor}`, item.sentiment || "中立");

            header.appendChild(titleWrap);
            header.appendChild(badge);
            row.appendChild(header);
            row.appendChild(createEl("div", "small text-muted mt-1", `${item.date || "--"} ・ ${item.source || "--"}`));
            if (item.summary) {
                row.appendChild(createEl("div", "small mt-1", item.summary));
            }
            listDiv.appendChild(row);
        });
    }

    function renderFinancialsTab(finData) {
        const grid = document.getElementById("fin-metrics-grid");
        const qWrap = document.getElementById("fin-quarters-container");
        clearEl(grid);
        clearEl(qWrap);

        const m = (finData || {}).metrics || {};
        const items = [
            ["PE (TTM)", m.pe],
            ["PB", m.pb],
            ["殖利率 (%)", m.dividend_yield],
            ["月營收月增率 (%)", m.revenue_mom],
            ["月營收年增率 (%)", m.revenue_yoy],
            ["季／年營收成長率 (%)", m.revenue_growth],
            ["EPS", m.eps],
            ["ROE (%)", m.roe],
            ["毛利率 (%)", m.gross_margin],
            ["營業利益率 (%)", m.operating_margin],
            ["負債比率 (%)", m.debt_to_equity],
            ["自由現金流", m.free_cash_flow],
            ["市值", m.market_cap],
        ];
        items.forEach(([k, v]) => {
            const col = createEl("div", "col-md-4");
            const box = createEl("div", "p-2 border rounded");
            box.appendChild(createEl("div", "small text-muted", k));
            box.appendChild(createEl("div", "fw-bold", v !== undefined && v !== null ? v : "N/A"));
            col.appendChild(box);
            grid.appendChild(col);
        });

        const quarters = (finData || {}).quarterly_raw || [];
        if (quarters.length > 0) {
            qWrap.appendChild(createEl("h6", "fw-bold mt-2 mb-2", "近期季度財報關鍵科目"));
            quarters.slice(0, 4).forEach((q) => {
                const card = createEl("div", "p-2 border rounded mb-2 small");
                card.appendChild(createEl("div", "fw-bold text-primary mb-1", `${q.year} Q${q.quarter}`));
                const pairs = Object.entries(q.items || {}).slice(0, 8).map(([ik, iv]) => `${ik}: ${iv}`).join(" | ");
                card.appendChild(createEl("div", "text-muted", pairs || "無科目明細"));
                qWrap.appendChild(card);
            });
        }
    }

    function renderChipsAndMacroTab(chipsData, macroData) {
        const chipsDiv = document.getElementById("chips-container");
        const macroDiv = document.getElementById("macro-container");
        clearEl(chipsDiv);
        clearEl(macroDiv);

        chipsDiv.appendChild(createEl("h6", "fw-bold mb-2", "法人籌碼動向"));
        if (!chipsData || (!chipsData.summary && !(chipsData.holders || []).length)) {
            chipsDiv.appendChild(createEl("div", "text-muted small", "尚無籌碼明細資料。"));
        } else if (chipsData.market === "TW") {
            const s = chipsData.summary || {};
            chipsDiv.appendChild(
                createEl(
                    "div",
                    "p-2 border rounded small mb-2",
                    `近 5 日累計買賣超（股）：外資 ${formatCompactNum(s.foreign_net_5d)} | 投信 ${formatCompactNum(s.trust_net_5d)} | 自營商 ${formatCompactNum(s.dealer_net_5d)} | 合計 ${formatCompactNum(s.total_net_5d)}`
                )
            );
            (chipsData.recent_rows || []).slice(0, 5).forEach((r) => {
                chipsDiv.appendChild(
                    createEl(
                        "div",
                        "small text-muted border-bottom py-1",
                        `${r.date} ：外資 ${r.foreign_net} / 投信 ${r.trust_net} / 自營商 ${r.dealer_net}`
                    )
                );
            });
        } else {
            (chipsData.holders || []).slice(0, 8).forEach((h) => {
                chipsDiv.appendChild(
                    createEl(
                        "div",
                        "small border-bottom py-1",
                        `${h.holder_name} — 持股 ${formatCompactNum(h.shares)} (${(Number(h.pct_out || 0) * 100).toFixed(2)}%)`
                    )
                );
            });
        }

        macroDiv.appendChild(createEl("h6", "fw-bold mt-3 mb-2", "總體經濟最新指標"));
        const entries = Object.entries(macroData || {});
        if (entries.length === 0) {
            macroDiv.appendChild(createEl("div", "text-muted small", "尚無總經指標快取。"));
        } else {
            entries.forEach(([k, obj]) => {
                macroDiv.appendChild(createEl("div", "small border-bottom py-1", `${k}: ${obj.value} (${obj.date})`));
            });
        }
    }

    function renderValuationTab(valData) {
        const valDiv = document.getElementById("valuation-container");
        clearEl(valDiv);

        if (!valData || valData.error) {
            valDiv.appendChild(createEl("div", "text-muted", (valData && valData.error) || "尚無合理估值計算結果。"));
            return;
        }

        const fmtPct = (v) => (v !== null && v !== undefined && Number.isFinite(Number(v)) ? `${(Number(v) * 100).toFixed(2)}%` : "N/A");
        const rows = valData.is_etf
            ? [
                ["標的類型", "ETF 淨值估值"],
                ["幣別", valData.currency || "--"],
                ["目前市價", valData.current_price],
                ["ETF 預估淨值 (NAV)", valData.nav_price ?? valData.fair_value],
                ["折溢價率 (%)", valData.discount_premium_pct !== null && valData.discount_premium_pct !== undefined ? `${Number(valData.discount_premium_pct).toFixed(2)}%` : "N/A"],
                ["近一年配息殖利率 (%)", valData.dividend_yield !== null && valData.dividend_yield !== undefined ? `${Number(valData.dividend_yield).toFixed(2)}%` : "N/A"],
                ["預估潛在空間 (NAV/市價)", fmtPct(valData.upside)],
                ["淨值狀態", valData.nav_status || "--"],
            ]
            : [
                ["幣別", valData.currency || "--"],
                ["目前市價", valData.current_price],
                ["綜合合理價值 (Blended Fair Value)", valData.fair_value],
                ["DCF 模型估值", valData.dcf_value],
                ["P/E 相對估值", valData.pe_value],
                ["P/B 相對估值", valData.pb_value],
                ["Graham 價值", valData.graham_value],
                ["潛在空間 (Upside)", fmtPct(valData.upside)],
                ["WACC 折現率", fmtPct(valData.wacc)],
                ["永續成長率 (Terminal Growth)", fmtPct(valData.terminal_growth)],
            ];

        const grid = createEl("div", "row g-2");
        rows.forEach(([label, v]) => {
            const col = createEl("div", "col-md-4");
            const box = createEl("div", "p-2 border rounded");
            box.appendChild(createEl("div", "small text-muted", label));
            box.appendChild(createEl("div", "fw-bold", v !== undefined && v !== null ? v : "N/A"));
            col.appendChild(box);
            grid.appendChild(col);
        });
        valDiv.appendChild(grid);

        if (valData.is_flagged) {
            valDiv.appendChild(createEl("div", "alert alert-warning mt-3 mb-0 small", `防護標記提醒：${valData.flag_reason}`));
        }
    }

    function renderDisambiguation(groups, originalQuery) {
        const box = document.getElementById("disambiguation-box");
        clearEl(box);
        if (!groups || groups.length === 0) {
            box.classList.add("d-none");
            return;
        }
        box.classList.remove("d-none");
        box.appendChild(createEl("div", "fw-bold mb-2", "請選擇確認要分析的股票標的："));

        groups.forEach((grp) => {
            const row = createEl("div", "mb-2");
            row.appendChild(createEl("div", "small text-muted mb-1", `搜尋關鍵詞「${grp.query_term}」命中多筆：`));
            const btnWrap = createEl("div", "d-flex flex-wrap gap-2");
            (grp.candidates || []).forEach((cand) => {
                const btn = createEl(
                    "button",
                    "btn btn-sm btn-outline-primary",
                    `${cand.name} (${cand.valuation_symbol}) [${cand.board || cand.market}]`
                );
                btn.type = "button";
                btn.addEventListener("click", () => {
                    box.classList.add("d-none");
                    executeAnalysis(originalQuery, cand.valuation_symbol, cand.market);
                });
                btnWrap.appendChild(btn);
            });
            row.appendChild(btnWrap);
            box.appendChild(row);
        });
    }

    function pollBackgroundRefresh(ticker) {
        if (refreshPollTimer) {
            clearInterval(refreshPollTimer);
            refreshPollTimer = null;
        }
        const pollBox = document.getElementById("refresh-poll-box");
        if (!pollBox) return;
        pollBox.classList.remove("d-none");
        pollBox.textContent = `已於背景啟動 ${ticker} 最新股價或新聞同步...`;

        let tries = 0;
        refreshPollTimer = setInterval(async () => {
            tries += 1;
            const res = await apiFetch(`/wiki/api/refresh-status/${encodeURIComponent(ticker)}/`, { method: "GET" });
            if (!res.ok || !res.data || tries >= 40) {
                clearInterval(refreshPollTimer);
                refreshPollTimer = null;
                return;
            }
            const pr = res.data.price_refresh || {};
            const nr = res.data.news_refresh || {};
            pollBox.textContent = `資料更新進度 (${ticker})：行情與財報 [${pr.status || "idle"}] ${pr.message || ""} | 新聞 [${nr.status || "idle"}] ${nr.message || ""}`;
            if (pr.status !== "running" && nr.status !== "running") {
                clearInterval(refreshPollTimer);
                refreshPollTimer = null;
            }
        }, 3000);
    }

    function renderAnalysisResult(data) {
        const items = data.items || [];
        if (items.length === 0) return;

        const first = items[0];
        const target = first.target || {};
        const bundle = first.bundle || {};
        const analysis = first.analysis || {};
        const freshness = first.freshness || {};

        document.getElementById("analysis-empty-state").classList.add("d-none");
        document.getElementById("analysis-result-container").classList.remove("d-none");

        // 每次新分析皆預設切回第一個分頁「AI 投研報告」
        const firstTabBtn = document.getElementById("tab-report-btn");
        if (firstTabBtn && typeof bootstrap !== "undefined" && bootstrap.Tab) {
            bootstrap.Tab.getOrCreateInstance(firstTabBtn).show();
        }

        renderResolvedContext(data.resolved, freshness);

        document.getElementById("res-stock-title").textContent = `${target.name || target.symbol} (${target.valuation_symbol || target.symbol})`;
        document.getElementById("res-market-badge").textContent = `${target.market || "--"} ・ ${target.industry || target.board || "--"}`;

        const ratingBadge = document.getElementById("res-rating-badge");
        ratingBadge.className = "badge fs-6";
        const rating = analysis.rating || "中立觀望";
        if (rating.includes("多")) {
            ratingBadge.classList.add("bg-success");
        } else if (rating.includes("防") || rating.includes("空")) {
            ratingBadge.classList.add("bg-danger");
        } else {
            ratingBadge.classList.add("bg-warning", "text-dark");
        }
        ratingBadge.textContent = `${rating} (信心 ${analysis.confidence_score || 50})`;

        document.getElementById("res-model-badge").textContent = analysis.model_display_name || analysis.model_source || "Gemini";
        const usage = analysis.usage || {};
        document.getElementById("res-token-badge").textContent = usage.total_tokens
            ? `${formatCompactNum(usage.total_tokens)} tok ($${Number(usage.estimated_cost_usd || 0).toFixed(5)})`
            : "Fallback Mode";

        document.getElementById("res-headline").textContent = analysis.headline || "分析完成";

        const thesisList = document.getElementById("res-thesis-list");
        clearEl(thesisList);
        (analysis.key_thesis || []).forEach((pt) => {
            thesisList.appendChild(createEl("li", "mb-1", pt));
        });

        const riskList = document.getElementById("res-risk-list");
        clearEl(riskList);
        (analysis.risk_factors || []).forEach((rf) => {
            riskList.appendChild(createEl("li", "mb-1", rf));
        });

        renderSafeMarkdown(document.getElementById("tab-report"), analysis.report_markdown || "");
        renderPriceTab(bundle.price, target);
        renderNewsTab(bundle.news);
        renderFinancialsTab(bundle.financials);
        renderChipsAndMacroTab(bundle.chips, bundle.macro);
        renderValuationTab(bundle.valuation);

        if (freshness.refresh_triggered || freshness.news_refresh_triggered) {
            pollBackgroundRefresh(target.valuation_symbol || target.symbol);
        }
        if (data.usage_metrics) {
            renderUsageMetrics(data.usage_metrics);
        }
        prependHistoryItem(data.resolved, analysis);
    }

    function prependHistoryItem(resolved, analysis) {
        const container = document.getElementById("history-list-container");
        const countBadge = document.getElementById("history-count-badge");
        if (!container || !resolved) return;

        let listGroup = container.querySelector(".list-group");
        if (!listGroup) {
            clearEl(container);
            listGroup = createEl("div", "list-group list-group-flush");
            container.appendChild(listGroup);
        }

        const qText = resolved.sanitized_query || "";
        const modelName = (analysis && (analysis.model_display_name || analysis.model_source)) || "AI";
        const now = new Date();
        const tsStr = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")} ${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;

        const btn = createEl("button", "list-group-item list-group-item-action history-item-btn");
        btn.type = "button";
        btn.setAttribute("data-query", qText);
        btn.appendChild(createEl("div", "fw-semibold text-truncate", qText));
        btn.appendChild(createEl("div", "text-muted small", `${tsStr} ・ ${modelName}`));
        btn.addEventListener("click", () => {
            document.getElementById("ai-query-input").value = qText;
            document.getElementById("ai-query-input").focus();
        });

        listGroup.insertBefore(btn, listGroup.firstChild);
        if (countBadge) {
            const cur = parseInt(countBadge.textContent || "0", 10) || 0;
            countBadge.textContent = String(cur + 1);
        }
    }

    async function executeAnalysis(queryText, selectedSymbol = "", selectedMarket = "") {
        const root = document.getElementById("ai-workspace-root");
        const urlAnalyze = root.getAttribute("data-url-analyze");
        const autoRefresh = document.getElementById("chk-auto-refresh").checked;
        const btnRun = document.getElementById("btn-run-analysis");
        const btnResolve = document.getElementById("btn-preview-resolve");

        hideAlert();
        document.getElementById("disambiguation-box").classList.add("d-none");
        btnRun.disabled = true;
        btnResolve.disabled = true;
        btnRun.textContent = "分析執行中...";

        try {
            const res = await apiFetch(urlAnalyze, {
                method: "POST",
                body: JSON.stringify({
                    query: queryText,
                    selected_symbol: selectedSymbol,
                    selected_market: selectedMarket,
                    auto_refresh: autoRefresh,
                }),
            });

            if (res.data.status === "needs_confirmation") {
                renderResolvedContext(res.data.resolved, null);
                renderDisambiguation((res.data.resolved || {}).disambiguation || [], queryText);
                showAlert("info", res.data.message || "請點選標的以繼續分析。");
                return;
            }

            if (!res.ok || res.data.status !== "success") {
                showAlert("danger", res.data.error || "分析請求失敗，請確認輸入內容。");
                return;
            }

            renderAnalysisResult(res.data);
        } catch (err) {
            showAlert("danger", "連線至分析服務失敗，請確認伺服器狀態。");
        } finally {
            btnRun.disabled = false;
            btnResolve.disabled = false;
            btnRun.textContent = "開始 AI 分析";
        }
    }

    document.addEventListener("DOMContentLoaded", function () {
        const root = document.getElementById("ai-workspace-root");
        if (!root) return;

        // 初始化初始用量儀表
        const initScript = document.getElementById("initial-metrics-data");
        if (initScript && initScript.textContent) {
            try {
                const parsedMetrics = JSON.parse(initScript.textContent);
                renderUsageMetrics(parsedMetrics);
            } catch (e) {
                // ignore malformed initial JSON
            }
        }

        // 解鎖驗證碼事件
        const unlockForm = document.getElementById("session-unlock-form");
        if (unlockForm) {
            unlockForm.addEventListener("submit", async (e) => {
                e.preventDefault();
                const passInput = document.getElementById("unlock-passcode-input");
                const errBox = document.getElementById("unlock-error-box");
                errBox.classList.add("d-none");
                const res = await apiFetch(root.getAttribute("data-url-unlock"), {
                    method: "POST",
                    body: JSON.stringify({ passcode: passInput.value }),
                });
                if (res.ok && res.data.authorized) {
                    window.location.reload();
                } else {
                    errBox.textContent = res.data.error || "驗證失敗";
                    errBox.classList.remove("d-none");
                }
            });
        }

        // 切換趨勢圖顯示
        const btnToggleChart = document.getElementById("btn-toggle-usage-chart");
        if (btnToggleChart) {
            btnToggleChart.addEventListener("click", async () => {
                const collapse = document.getElementById("usage-chart-collapse");
                collapse.classList.toggle("d-none");
                if (!collapse.classList.contains("d-none")) {
                    const res = await apiFetch(root.getAttribute("data-url-usage"), { method: "GET" });
                    if (res.ok && res.data.metrics) {
                        renderUsageMetrics(res.data.metrics);
                    }
                }
            });
        }

        // 重新整理用量按鈕
        const btnRefreshUsage = document.getElementById("btn-refresh-usage");
        if (btnRefreshUsage) {
            btnRefreshUsage.addEventListener("click", async () => {
                const res = await apiFetch(root.getAttribute("data-url-usage"), { method: "GET" });
                if (res.ok && res.data.metrics) {
                    renderUsageMetrics(res.data.metrics);
                }
            });
        }

        // 儲存配額設定
        const btnSaveQuota = document.getElementById("btn-save-quota-config");
        if (btnSaveQuota) {
            btnSaveQuota.addEventListener("click", async () => {
                const alertBox = document.getElementById("quota-modal-alert");
                alertBox.classList.add("d-none");
                const payload = {
                    tier_name: document.getElementById("cfg-tier-name").value.trim(),
                    daily_request_limit: Number(document.getElementById("cfg-rpd").value),
                    daily_token_limit: Number(document.getElementById("cfg-tpd").value),
                    rpm_limit: Number(document.getElementById("cfg-rpm").value),
                    tpm_limit: Number(document.getElementById("cfg-tpm").value),
                    daily_budget_usd: Number(document.getElementById("cfg-budget").value),
                    degrade_pct: Number(document.getElementById("cfg-degrade-pct").value),
                };
                const res = await apiFetch(root.getAttribute("data-url-usage-config"), {
                    method: "POST",
                    body: JSON.stringify(payload),
                });
                if (res.ok && res.data.status === "success") {
                    renderUsageMetrics(res.data.metrics);
                    alertBox.className = "alert alert-success py-2 small mb-0 mt-2";
                    alertBox.textContent = "付費配額設定已儲存。";
                    alertBox.classList.remove("d-none");
                } else {
                    alertBox.className = "alert alert-danger py-2 small mb-0 mt-2";
                    alertBox.textContent = res.data.error || "儲存失敗";
                    alertBox.classList.remove("d-none");
                }
            });
        }

        // 預檢解析按鈕
        const btnResolve = document.getElementById("btn-preview-resolve");
        if (btnResolve) {
            btnResolve.addEventListener("click", async () => {
                const q = document.getElementById("ai-query-input").value.trim();
                if (!q) {
                    showAlert("warning", "請先輸入任務或股票描述。");
                    return;
                }
                hideAlert();
                btnResolve.disabled = true;
                try {
                    const res = await apiFetch(root.getAttribute("data-url-resolve"), {
                        method: "POST",
                        body: JSON.stringify({ query: q }),
                    });
                    if (res.ok && res.data.status === "ok") {
                        renderResolvedContext(res.data, null);
                        renderDisambiguation(res.data.disambiguation || [], q);
                        if (!(res.data.targets || []).length && !(res.data.disambiguation || []).length) {
                            showAlert("warning", "尚未識別到有效標的，請補上股票代號或名稱。");
                        }
                    } else {
                        showAlert("danger", res.data.error || "解析失敗");
                    }
                } finally {
                    btnResolve.disabled = false;
                }
            });
        }

        // 開始分析按鈕
        const btnRun = document.getElementById("btn-run-analysis");
        if (btnRun) {
            btnRun.addEventListener("click", () => {
                const q = document.getElementById("ai-query-input").value.trim();
                if (!q) {
                    showAlert("warning", "請先輸入欲分析的文字敘述。");
                    return;
                }
                executeAnalysis(q);
            });
        }

        // Ctrl+Enter 快捷送出
        const queryInput = document.getElementById("ai-query-input");
        if (queryInput) {
            queryInput.addEventListener("keydown", (e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                    e.preventDefault();
                    btnRun.click();
                }
            });
        }

        // 快捷範例按鈕
        document.querySelectorAll(".example-prompt-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                const promptText = btn.getAttribute("data-prompt") || "";
                document.getElementById("ai-query-input").value = promptText;
                document.getElementById("ai-query-input").focus();
            });
        });

        // 歷史紀錄點選
        document.querySelectorAll(".history-item-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                const q = btn.getAttribute("data-query") || "";
                document.getElementById("ai-query-input").value = q;
                document.getElementById("ai-query-input").focus();
            });
        });

        // 清除輸入參數
        const btnClearInputs = document.getElementById("btn-clear-inputs");
        if (btnClearInputs) {
            btnClearInputs.addEventListener("click", () => {
                document.getElementById("ai-query-input").value = "";
                document.getElementById("disambiguation-box").classList.add("d-none");
                document.getElementById("resolved-context-card").classList.add("d-none");
                document.getElementById("refresh-poll-box").classList.add("d-none");
                document.getElementById("analysis-result-container").classList.add("d-none");
                document.getElementById("analysis-empty-state").classList.remove("d-none");
                hideAlert();
                if (refreshPollTimer) {
                    clearInterval(refreshPollTimer);
                    refreshPollTimer = null;
                }
            });
        }

        // 清除本機 Session 紀錄
        const btnClearHistory = document.getElementById("btn-clear-history");
        if (btnClearHistory) {
            btnClearHistory.addEventListener("click", async () => {
                const res = await apiFetch(root.getAttribute("data-url-history-clear"), {
                    method: "POST",
                    body: JSON.stringify({}),
                });
                if (res.ok && res.data.status === "success") {
                    const container = document.getElementById("history-list-container");
                    clearEl(container);
                    container.appendChild(createEl("div", "text-muted small text-center py-3", "尚無分析紀錄"));
                    document.getElementById("history-count-badge").textContent = "0";
                    showAlert("success", "已清除當前會話分析紀錄。");
                }
            });
        }
    });
})();
