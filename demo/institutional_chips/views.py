"""institutional_chips/views.py — Dedicated institutional investor chips dashboard. Updated: 2026-08-19."""

from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from stock_Django import mySQL_OP, stock_chart
from stock_Django.stock_utils import StockUtils


@ensure_csrf_cookie
def chips_view(request):
    """Render the institutional chips analysis page with top buyers/sellers and per-stock trends."""
    chart = stock_chart.chart_create()
    SQL_OP = mySQL_OP.OP_Fun()

    buysell_json = None
    comparison_json = None
    us_investor_json = []
    error = None

    try:
        from django.core.cache import cache as dj_cache
        ssr_cache_key = "chips_ssr_tw_overview_v2"
        cached_ssr = dj_cache.get(ssr_cache_key)
        if isinstance(cached_ssr, dict) and cached_ssr.get("buysell_json"):
            buysell_json = cached_ssr.get("buysell_json")
            comparison_json = cached_ssr.get("comparison_json")
        else:
            # TW Data
            tw_data = SQL_OP.get_latest_investor_data(days=10)
            tw_data_clean = StockUtils.transfer_numeric(tw_data)

            if not tw_data_clean.empty:
                buysell_json = _sanitize_json_payload(chart.investor_buysell_top_apex(tw_data_clean, amount=10))
                comparison_json = _sanitize_json_payload(chart.investor_comparison_apex(tw_data_clean, amount=5, days=5))
                dj_cache.set(
                    ssr_cache_key,
                    {"buysell_json": buysell_json, "comparison_json": comparison_json},
                    300,
                )
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"Chips TW view error: {e}")
        error = f"Failed to load TW chip data: {e}"

    # US Data (Benchmark tickers for dashboard) - Empty initially, loaded on demand via AJAX
    us_investor_json = []

    from sec_edgar.services.edgar_institution_service import EdgarInstitutionService
    service_inst = EdgarInstitutionService()
    known_institutions = service_inst.KNOWN_INSTITUTIONS
    current_cik = request.GET.get('cik', '0001067983').strip()

    return render(request, 'institutional_chips/index.html', {
        'buysell_json': buysell_json,
        'comparison_json': comparison_json,
        'us_investor_json': us_investor_json,
        'error': error,
        'known_institutions': known_institutions,
        'current_cik': current_cik,
    })


from datetime import date, datetime
from decimal import Decimal
import math
from django.http import JsonResponse
from stock_Django import data_freshness
import time


def _sanitize_json_payload(obj):
    """遞迴轉換 Decimal、date/datetime、numpy 型別與 NaN/Inf，杜絕 JsonResponse 序列化錯誤與前端 NaN 破版。"""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_payload(v) for v in obj]
    if isinstance(obj, Decimal):
        val = float(obj)
        return 0.0 if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        return _sanitize_json_payload(obj.item())
    if isinstance(obj, float):
        return 0.0 if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def refresh_tw_api(request):
    """Trigger background refresh for Taiwan investor, margin, and chip data (CSRF protected)."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    current = data_freshness.get_refresh_status("TW_ALL")
    if current.get('status') == 'running':
        return JsonResponse({'status': 'running', 'message': current.get('message', '台股籌碼更新進行中')})

    now = time.time()
    label = "TW_ALL"
    if label in data_freshness._investor_cooldown and (now - data_freshness._investor_cooldown[label]) < 300:
        return JsonResponse({'error': '冷卻保護中，請於 5 分鐘後再試。'}, status=429)

    data_freshness._investor_cooldown[label] = now

    import threading
    thread = threading.Thread(target=data_freshness.refresh_tw_investor_background, daemon=True)
    thread.start()

    return JsonResponse({'status': 'started', 'message': '台股籌碼與融資融券背景更新已啟動'})


def refresh_us_api(request):
    """Trigger background refresh for USA investor data (CSRF protected)."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    current = data_freshness.get_refresh_status("US_ALL")
    if current.get('status') == 'running':
        return JsonResponse({'status': 'running', 'message': current.get('message', '美股籌碼更新進行中')})

    now = time.time()
    label = "US_ALL"
    if label in data_freshness._investor_cooldown and (now - data_freshness._investor_cooldown[label]) < 300:
        return JsonResponse({'error': '冷卻保護中，請於 5 分鐘後再試。'}, status=429)

    data_freshness._investor_cooldown[label] = now

    import threading
    thread = threading.Thread(target=data_freshness.refresh_us_investor_background, daemon=True)
    thread.start()

    return JsonResponse({'status': 'started', 'message': '美股機構持股背景更新已啟動'})


def refresh_status_api(request, market):
    """Poll the status of the background update."""
    label = "TW_ALL" if market.lower() == 'tw' else "US_ALL"
    status = data_freshness.get_refresh_status(label)
    return JsonResponse(status)


from django.core.cache import cache
import pandas as pd
import numpy as np

def api_us_stocks_list(request):
    """
    回傳美股股票清單供 SEC EDGAR Ticker 選擇器使用。
    支援 q 參數進行模糊搜尋，限制回傳 50 筆以避免前端卡頓。
    """
    try:
        from market_data.models import StockUS
        from django.db.models import Q

        q = request.GET.get('q', '').strip()
        if q:
            stocks = StockUS.objects.filter(
                Q(symbol__icontains=q) | Q(name__icontains=q)
            ).order_by('symbol')[:50]
        else:
            stocks = StockUS.objects.all().order_by('symbol')[:500]

        data = [{'symbol': s.symbol, 'name': s.name} for s in stocks]
        return JsonResponse({'stocks': data})
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_us_stocks_list error: {e}")
        return JsonResponse({'stocks': [], 'error': str(e)})


def api_industry_flow(request):
    """
    API endpoint returning industry money flow (treemap data) and top 10 stocks per industry.
    """
    try:
        # 1. Parse GET parameters with fallbacks
        days = int(request.GET.get('days', 10))
        w1 = float(request.GET.get('w1', 0.5))
        w2 = float(request.GET.get('w2', 0.3))
        w3 = float(request.GET.get('w3', 0.2))

        # Clamp days between 1 and 30 to prevent abuse
        days = max(1, min(30, days))

        # 2. Normalize weights
        total_w = w1 + w2 + w3
        if total_w > 0:
            w1 /= total_w
            w2 /= total_w
            w3 /= total_w
        else:
            w1, w2, w3 = 0.5, 0.3, 0.2

        # 3. Check Cache
        cache_key = f"industry_flow_{days}_{w1:.2f}_{w2:.2f}_{w3:.2f}"
        cached_data = cache.get(cache_key)
        if cached_data:
            return JsonResponse(cached_data)

        # 4. Fetch summary from SQL OP
        from stock_Django.mySQL_OP import OP_Fun
        sql = OP_Fun()
        df = sql.get_industry_investor_summary(days)

        if df.empty:
            return JsonResponse({'industries': [], 'top_stocks': {}})

        # 5. Calculate scores for each stock
        def normalize_series(series, default=50.0):
            s_min = series.min()
            s_max = series.max()
            if s_max > s_min:
                return (series - s_min) / (s_max - s_min) * 100
            return series * 0.0 + default

        # net buy ratio = total_net_buy / total_volume
        df['net_buy_ratio'] = df.apply(
            lambda r: r['total_net_buy'] / r['total_volume'] if r['total_volume'] > 0 else 0,
            axis=1
        )

        # Normalize factors
        net_buy_score = normalize_series(df['net_buy_ratio'])
        consec_score = normalize_series(df['consec_buys'])

        # Margin settlement score: decrease in margin, increase in short
        margin_dec_score = normalize_series(-df['margin_change'])
        short_inc_score = normalize_series(df['short_change'])
        settlement_score = 0.5 * margin_dec_score + 0.5 * short_inc_score

        # Calculate total score
        df['score'] = w1 * net_buy_score + w2 * consec_score + w3 * settlement_score

        # 6. Aggregate at Industry level
        # Explicitly convert to string and strip spaces for safety
        df['industry'] = df['industry'].astype(str).str.strip()
        industry_groups = df.groupby('industry')

        treemap_data = []
        top_stocks_by_industry = {}

        for name, group in industry_groups:
            # Skip invalid or empty industry names
            if not name or name in ['0', '0.0', 'nan', 'None', '']:
                continue

            # Aggregate volume value and net flow
            ind_net_flow = float(group['accum_net_flow'].sum())
            ind_volume_value = float(group['accum_volume_value'].sum())

            # Format and append industry-level data point
            # We scale volume_value to Millions for cleaner numbers in Treemap
            treemap_data.append({
                'x': str(name),
                'y': round(ind_volume_value / 1000000.0, 2), # Unit: Millions
                'net_flow': round(ind_net_flow, 2)            # Unit: Thousands NTD
            })

            # Top 10 stocks ranking
            top_10 = group.sort_values(by='score', ascending=False).head(10)
            stocks_list = []
            for i, (_, row) in enumerate(top_10.iterrows(), 1):
                stocks_list.append({
                    'rank': i,
                    'number': str(row['number']),
                    'name': str(row['證券名稱']),
                    'close': float(row['Close']),
                    'net_flow': float(row['accum_net_flow']),
                    'consec_buys': int(row['consec_buys']),
                    'score': round(float(row['score']), 1)
                })
            top_stocks_by_industry[str(name)] = stocks_list

        result = {
            'industries': treemap_data,
            'top_stocks': top_stocks_by_industry
        }

        # Cache results for 10 minutes (600 seconds)
        result = _sanitize_json_payload(result)
        cache.set(cache_key, result, 600)

        return JsonResponse(result)

    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_industry_flow error: {e}")
        return JsonResponse({'error': str(e)}, status=500)


def api_master_selection(request):
    """
    大師選股 API (支援 巴菲特/彼得林區/威廉歐尼爾)
    """
    if request.method != 'GET':
        return JsonResponse({'error': 'GET required'}, status=405)

    market = request.GET.get('market', 'tw').lower()
    if market not in ['tw', 'us']:
        return JsonResponse({'error': 'Invalid market'}, status=400)

    master = request.GET.get('master', 'buffett').lower()
    if master not in ['buffett', 'lynch', 'oneil']:
        return JsonResponse({'error': 'Invalid master name'}, status=400)

    from valuation.models import MasterSelection
    from valuation.services.master_selection_service import MasterSelectionService
    from django.utils import timezone
    from datetime import timedelta

    try:
        # 查詢是否有既有紀錄
        records = MasterSelection.objects.filter(market=market, master_name=master).order_by('rank')

        need_update = False
        if not records.exists():
            need_update = True
        else:
            latest_record = records.order_by('-updated_at').first()
            if timezone.now() - latest_record.updated_at > timedelta(hours=24):
                need_update = True

        force_refresh = request.GET.get('force', 'false').lower() == 'true'
        if need_update or force_refresh:
            service = MasterSelectionService()
            service.run_selection(market, master)
            records = MasterSelection.objects.filter(market=market, master_name=master).order_by('rank')

        # 批次參數化查詢產業別資訊以避免 N+1 與 SQL Injection
        symbols = [str(r.symbol).strip() for r in records if r.symbol]
        industry_map = {}
        if symbols:
            try:
                SQL_OP = mySQL_OP.OP_Fun()
                if market == 'tw':
                    query = "SELECT `有價證卷代號` as symbol, `產業別` as industry FROM `stock_table_tw` WHERE `有價證卷代號` IN :syms"
                else:
                    query = "SELECT `symbol`, `sector` as industry FROM `stock_metadata` WHERE `symbol` IN :syms"

                with SQL_OP.engine.connect() as conn:
                    from sqlalchemy import bindparam, text
                    stmt = text(query).bindparams(bindparam("syms", expanding=True))
                    df_ind = pd.read_sql(stmt, conn, params={"syms": list(symbols)})
                    if not df_ind.empty:
                        industry_map = df_ind.set_index('symbol')['industry'].to_dict()
            except Exception as ind_err:
                import logging
                logging.getLogger(__name__).warning(f"Failed to fetch industry mapping: {ind_err}")

        data = []
        for r in records:
            growth_val = float(r.net_income_growth) if r.net_income_growth else 0.0

            # 生成標準化的 display 字串 (防範 >= 300% 誤判)
            growth_display = f"{growth_val * 100:.2f}%"
            if master == 'buffett' and growth_val >= 3.0:
                growth_display = "> 300%"
            elif master == 'lynch':
                growth_display = "N/A" if growth_val >= 99.0 else ("> 5.0" if growth_val >= 5.0 else f"{growth_val:.2f}")
            elif master == 'oneil' and growth_val >= 3.0:
                growth_display = "> 300%"

            item_data = {
                'rank': r.rank,
                'symbol': r.symbol,
                'name': r.name,
                'close_price': float(r.close_price) if r.close_price else 0.0,
                'roe': float(r.roe) if r.roe else 0.0,
                'gross_margin': float(r.gross_margin) if r.gross_margin else 0.0,
                'debt_ratio': float(r.debt_ratio) if r.debt_ratio else 0.0,
                'net_income_growth': growth_val,
                'net_income_growth_display': growth_display,
                'score': float(r.score) if r.score else 0.0,
                'industry': industry_map.get(r.symbol, '其他/未分類')
            }
            data.append(item_data)

        return JsonResponse(_sanitize_json_payload({'status': 'success', 'data': data}))

    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_master_selection error: {e}")
        return JsonResponse({'error': str(e)}, status=500)


def api_us_holders(request):
    """
    獲取指定美股個股的持股機構佔比數據 (AJAX)
    """
    ticker = request.GET.get('ticker', '').strip().upper()
    if not ticker:
        return JsonResponse({'error': 'Ticker parameter is required'}, status=400)

    try:
        from stock_Django.stock_investor_us import USStockInvestorManager
        from stock_Django import stock_chart
        us_mgr = USStockInvestorManager()
        us_df = us_mgr.get_latest_holders(ticker, top_n=10)

        if not us_df.empty:
            chart = stock_chart.chart_create()
            us_plot_data = chart.investor_us_apex(us_df, symbol=ticker)
            if us_plot_data:
                return JsonResponse({'status': 'success', 'data': us_plot_data})
        return JsonResponse({'status': 'success', 'data': None})
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_us_holders error for {ticker}: {e}")
        return JsonResponse({'error': str(e)}, status=500)


# =========================================================================
# NotebookLM 籌碼面分析增強 API 端點 (NotebookLM Chip Analysis APIs)
# =========================================================================

def api_chip_deconstruction(request):
    """
    API 1: 籌碼解構與強弱手分流板 (Strong vs Weak Hands)
    分析三大法人連買/連賣與融資融券變化，區分強勢手（外資/投信/大戶）與弱勢手（散戶/誘多）。
    """
    days = int(request.GET.get('days', 10))
    try:
        SQL_OP = mySQL_OP.OP_Fun()
        df = SQL_OP.get_industry_investor_summary(days=days)

        if df.empty:
            return JsonResponse({'strong_hands': [], 'weak_hands_warning': []})

        # 強勢手 (Strong Hands): 法人連買 >= 2天, 融資減少或持平, 淨買超金額 > 0
        df_strong = df[(df['consec_buys'] >= 2) & (df['margin_change'] <= 0) & (df['accum_net_flow'] > 0)].sort_values('accum_net_flow', ascending=False).head(10)

        # 弱勢手/誘多警告 (Weak Hands Warning): 三大法人連賣 >= 2 天 且 累計淨賣超 < 0
        # 排序策略：若有融資暴增 (margin_change > 0) 則優先加權，並依法人累計淨賣出金額由大到小排序
        df_weak_candidates = df[(df['consec_sells'] >= 2) & (df['accum_net_flow'] < 0)].copy()
        if not df_weak_candidates.empty:
            # 加權分數：以累計淨賣出金額 (負值越大代表賣超越重) 為基礎，若融資暴增則再加權
            df_weak_candidates['risk_weight'] = df_weak_candidates['accum_net_flow'] - (df_weak_candidates['margin_change'].clip(lower=0) * 1000.0)
            df_weak = df_weak_candidates.sort_values('risk_weight', ascending=True).head(10)
        else:
            # 備援：若無連賣 >= 2 天，取全市場法人淨賣超最大的前 10 檔
            df_weak = df[df['accum_net_flow'] < 0].sort_values('accum_net_flow', ascending=True).head(10)

        def format_list(dataframe):
            res = []
            for _, row in dataframe.iterrows():
                close_val = row.get('Close', 0)
                consec_buys_val = row.get('consec_buys', 0)
                consec_sells_val = row.get('consec_sells', 0)
                margin_change_val = row.get('margin_change', 0)
                net_flow_val = row.get('accum_net_flow', 0)

                try:
                    safe_close = round(float(close_val or 0.0), 2) if pd.notna(close_val) else 0.0
                except (TypeError, ValueError):
                    safe_close = 0.0

                res.append({
                    'symbol': str(row.get('number', '')),
                    'name': str(row.get('證券名稱', row.get('number', ''))),
                    'close': safe_close,
                    'consec_buys': int(consec_buys_val) if pd.notna(consec_buys_val) else 0,
                    'consec_sells': int(consec_sells_val) if pd.notna(consec_sells_val) else 0,
                    'margin_change': int(margin_change_val) if pd.notna(margin_change_val) else 0,
                    'net_flow_m': round(float(net_flow_val) / 1000.0, 2) if pd.notna(net_flow_val) else 0.0, # 單位：百萬
                    'industry': str(row.get('industry', '其他'))
                })
            return res

        return JsonResponse(_sanitize_json_payload({
            'status': 'success',
            'strong_hands': format_list(df_strong),
            'weak_hands_warning': format_list(df_weak)
        }))
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_chip_deconstruction error: {e}")
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)


def api_shareholder_distribution(request):
    """
    API 2: 集保戶股權分散表 (真實資料庫查詢 400張/1000張大戶 vs 10張/20張散戶比率歷史趨勢)
    """
    raw_ticker = request.GET.get('ticker', '2330').strip().upper()
    clean_ticker = raw_ticker.replace('.TWO', '').replace('.TW', '').strip() or '2330'
    try:
        weeks = max(4, min(int(request.GET.get('weeks', 12)), 26))
    except ValueError:
        weeks = 12

    try:
        from stock_Django.stock_distribution_downloader import TDCCDistributionManager
        tdcc_mgr = TDCCDistributionManager()
        history = tdcc_mgr.get_or_fetch_history(clean_ticker, weeks=weeks)

        if not history:
            return JsonResponse({
                'status': 'success',
                'ticker': clean_ticker,
                'latest_date': None,
                'latest_large_pct': 0.0,
                'latest_small_pct': 0.0,
                'consec_weeks': 0,
                'trend_status': '尚無該標的集保資料',
                'chart_data': {'categories': [], 'series': []},
            })

        dates = [item['date'] for item in history]
        large_pcts = [float(item['large_pct']) for item in history]
        small_pcts = [float(item['small_pct']) for item in history]

        consec_weeks = 0
        for i in range(len(large_pcts) - 1, 0, -1):
            if large_pcts[i] >= large_pcts[i - 1]:
                consec_weeks += 1
            else:
                break

        if consec_weeks >= 2:
            trend_status = '籌碼持續集中（大戶增持）'
        elif len(large_pcts) >= 2 and large_pcts[-1] > large_pcts[-2]:
            trend_status = '大戶單週回補'
        else:
            trend_status = '籌碼發散或整理觀望'

        chart = stock_chart.chart_create()
        chart_json = chart.chart_shareholder_distribution_apex(dates, large_pcts, small_pcts)

        return JsonResponse(_sanitize_json_payload({
            'status': 'success',
            'ticker': clean_ticker,
            'latest_date': dates[-1],
            'latest_large_pct': large_pcts[-1],
            'latest_small_pct': small_pcts[-1],
            'consec_weeks': consec_weeks,
            'trend_status': trend_status,
            'chart_data': chart_json,
        }))
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_shareholder_distribution error: {e}")
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)


def api_key_branches(request):
    """
    API 3: 台股關鍵分點進出與主力買賣成本地圖 (真實多節點分點擷取與 MySQL 快取)
    """
    raw_ticker = request.GET.get('ticker', '2330').strip().upper()
    clean_ticker = raw_ticker.replace('.TWO', '').replace('.TW', '').strip() or '2330'
    try:
        days = int(request.GET.get('days', 1))
    except ValueError:
        days = 1
    force = request.GET.get('force', 'false').lower() == 'true'

    try:
        from stock_Django.broker_branch_service import BrokerBranchService
        svc = BrokerBranchService()
        payload = svc.get_key_branches(clean_ticker, days=days, force_refresh=force)
        branches = payload.get('branches') or []
        current_price = float(payload.get('current_price') or 0.0)

        branch_names = [b['name'] for b in branches]
        net_buys = [b['net_buy'] for b in branches]
        costs = [b['cost'] for b in branches]

        chart = stock_chart.chart_create()
        chart_data = chart.chart_broker_branches_apex(branch_names, net_buys, costs, current_price) if branches else {'categories': [], 'series': []}

        return JsonResponse(_sanitize_json_payload({
            'status': 'success',
            'ticker': clean_ticker,
            'days': payload.get('days', days),
            'report_date': payload.get('report_date'),
            'current_price': current_price,
            'branches': branches,
            'chart_data': chart_data,
        }))
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_key_branches error: {e}")
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)


def api_chip_divergence(request):
    """
    API 4: 外資散戶丟、大戶接 (籌碼分歧致勝選股器)
    結合真實法人買賣超、融資變動與集保大戶持股變化篩選洗盤潛力股。
    """
    try:
        from sqlalchemy import bindparam, text
        SQL_OP = mySQL_OP.OP_Fun()
        df = SQL_OP.get_industry_investor_summary(days=10)

        divergence_list = []
        if not df.empty:
            df_cand = df[(df['margin_change'] < 0) & (df['consec_buys'] == 0)].copy()
            if df_cand.empty:
                df_cand = df[df['margin_change'] < 0].copy()
            df_cand = df_cand.sort_values('margin_change', ascending=True).head(30)

            cand_nums = [str(x).strip() for x in df_cand['number'].tolist() if str(x).strip()]
            tdcc_delta_map = {}
            tdcc_latest_map = {}

            if cand_nums:
                with SQL_OP.engine.connect() as conn:
                    try:
                        rows_sum = conn.execute(
                            text("""
                                SELECT number, date, large_400_pct, large_1000_pct
                                FROM stock_tdcc_weekly_summary
                                WHERE number IN :nums
                                ORDER BY number ASC, date DESC
                            """).bindparams(bindparam("nums", expanding=True)),
                            {"nums": list(cand_nums)},
                        ).fetchall()
                        grouped_sum = {}
                        for r in rows_sum:
                            sym = str(r[0]).strip()
                            val = float(r[2] or r[3] or 0.0)
                            grouped_sum.setdefault(sym, []).append(val)
                        for sym, vals in grouped_sum.items():
                            tdcc_latest_map[sym] = vals[0]
                            if len(vals) >= 2:
                                tdcc_delta_map[sym] = round(vals[0] - vals[1], 2)
                    except Exception:
                        pass

                    missing_syms = [s for s in cand_nums if s not in tdcc_latest_map]
                    if missing_syms:
                        try:
                            rows_old = conn.execute(
                                text("""
                                    SELECT number, date, class_15_ratio
                                    FROM stock_shareholder_distribution
                                    WHERE number IN :nums
                                    ORDER BY number ASC, date DESC
                                """).bindparams(bindparam("nums", expanding=True)),
                                {"nums": list(missing_syms)},
                            ).fetchall()
                            grouped_old = {}
                            for r in rows_old:
                                sym = str(r[0]).strip()
                                grouped_old.setdefault(sym, []).append(float(r[2] or 0.0))
                            for sym, vals in grouped_old.items():
                                tdcc_latest_map[sym] = vals[0]
                                if len(vals) >= 2:
                                    tdcc_delta_map[sym] = round(vals[0] - vals[1], 2)
                        except Exception:
                            pass

            scored_rows = []
            for _, row in df_cand.iterrows():
                sym = str(row.get('number', '')).strip()
                delta = tdcc_delta_map.get(sym)
                latest_pct = tdcc_latest_map.get(sym)
                if delta is not None and delta < -0.5:
                    continue
                scored_rows.append((delta if delta is not None else 0.0, row, delta, latest_pct))

            scored_rows.sort(key=lambda item: (item[0], -float(item[1].get('margin_change', 0))), reverse=True)

            for _, row, delta, latest_pct in scored_rows[:10]:
                sym = str(row.get('number', '')).strip()
                if delta is not None:
                    holder_str = f"{'+' if delta >= 0 else ''}{delta:.2f}%"
                    label = "大戶逆勢吸籌" if delta > 0 else "散戶融資退場"
                elif latest_pct is not None and latest_pct > 0:
                    holder_str = f"大戶占 {latest_pct:.1f}%"
                    label = "融資沉澱整理"
                else:
                    holder_str = "待週報更新"
                    label = "融資退場觀察"

                divergence_list.append({
                    'symbol': sym,
                    'name': str(row.get('證券名稱', sym)).strip(),
                    'close': round(float(row.get('Close', 0) or 0.0), 2),
                    'foreign_sell_m': round(abs(float(row.get('accum_net_flow', 0) or 0.0)) / 1000.0, 2),
                    'large_holder_inc': holder_str,
                    'margin_dec_shares': abs(int(row.get('margin_change', 0) or 0)),
                    'status_label': label,
                    'industry': str(row.get('industry', '其他')).strip(),
                })

        return JsonResponse(_sanitize_json_payload({
            'status': 'success',
            'count': len(divergence_list),
            'data': divergence_list,
        }))
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"api_chip_divergence error: {e}")
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)



