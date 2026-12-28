# -*- coding: utf-8 -*-
"""
籌碼面修復與防禦機制單元測試模組 (Institutional Chips Unit Tests)
涵蓋 Evaluator 指定之 TC-01 ~ TC-04 驗證案例與市場別判斷、真實服務串接測試。
"""

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse


class ChipsDefensiveAndIntegrationTests(TestCase):
    """驗證籌碼面 SQL 分批、盤中空回應防禦、CSRF/防連點與 Big5 亂碼容錯。"""

    def test_tc01_sql_date_chunking_500_dates(self):
        """TC-01: 傳入 500 個日期至 get_latest_investor_data 時，應自動以每批 50 日分批參數化查詢。"""
        from stock_Django.mySQL_OP import OP_Fun

        base_dt = date(2026, 12, 2)
        dates_500 = [(base_dt - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(500)]

        observed_batch_sizes = []

        def fake_read_sql(sql_obj, con=None, params=None, **kwargs):
            batch = params.get("dates") if params else ()
            observed_batch_sizes.append(len(batch))
            d0 = batch[0]
            if "stock_investor_tw" in str(sql_obj):
                return pd.DataFrame([{
                    "date": d0,
                    "number": "2330",
                    "name": "台積電",
                    "foreign_net": 1000,
                    "trust_net": 200,
                    "dealer_net": -50,
                    "total_net": 1150,
                }])
            return pd.DataFrame([{
                "date": d0,
                "number": "2317",
                "證券名稱": "鴻海",
                "外陸資買進股數(不含外資自營商)": 500,
                "外陸資賣出股數(不含外資自營商)": 200,
                "外陸資買賣超股數(不含外資自營商)": 300,
                "外資自營商買進股數": 0,
                "外資自營商賣出股數": 0,
                "外資自營商買賣超股數": 0,
                "投信買進股數": 100,
                "投信賣出股數": 0,
                "投信買賣超股數": 100,
                "自營商買賣超股數": 50,
                "自營商買進股數(自行買賣)": 50,
                "自營商賣出股數(自行買賣)": 0,
                "自營商買賣超股數(自行買賣)": 50,
                "自營商買進股數(避險)": 0,
                "自營商賣出股數(避險)": 0,
                "自營商買賣超股數(避險)": 0,
                "三大法人買賣超股數": 450,
            }])

        sql_op = OP_Fun.__new__(OP_Fun)
        sql_op.engine = MagicMock()

        with patch("stock_Django.mySQL_OP.pd.read_sql", side_effect=fake_read_sql):
            merged = sql_op.get_latest_investor_data(days=500, target_dates=dates_500, chunk_size=50)

        # 新表 10 批 + 舊表 10 批 = 20 次分批查詢，每批皆 <= 50 個日期
        self.assertEqual(len(observed_batch_sizes), 20)
        self.assertTrue(all(sz == 50 for sz in observed_batch_sizes))
        self.assertFalse(merged.empty)
        self.assertIn("2330", merged["number"].tolist())
        self.assertIn("2317", merged["number"].tolist())

    def test_tc02_intraday_empty_api_never_triggers_selenium(self):
        """TC-02: 盤中或休市 API 回傳 HTTP 200 空資料時，絕不啟動容器 Selenium。"""
        from stock_Django.stock_investor import StockInvestorManager
        from stock_Django.stock_investor_tpex import TPExInvestorManager

        twse_mgr = StockInvestorManager.__new__(StockInvestorManager)
        twse_mgr.sql = MagicMock()
        twse_mgr.url = "https://www.twse.com.tw/zh/trading/foreign/t86.html"

        mock_resp_twse = MagicMock()
        mock_resp_twse.status_code = 200
        mock_resp_twse.json.return_value = {"stat": "OK", "data": [], "fields": []}

        with patch("requests.get", return_value=mock_resp_twse), \
             patch.object(twse_mgr, "get_last_date", return_value=date.today() - timedelta(days=1)), \
             patch("stock_Django.stock_investor.webdriver.Chrome") as mock_chrome, \
             patch("time.sleep"):
            # 若今天是週末則直接測 _fetch_via_twse_api
            df_empty = twse_mgr._fetch_via_twse_api(date(2026, 12, 3))
            self.assertIsNotNone(df_empty)
            self.assertTrue(df_empty.empty)
            twse_mgr.update_investor_data()
            mock_chrome.assert_not_called()

        tpex_mgr = TPExInvestorManager.__new__(TPExInvestorManager)
        tpex_mgr.sql = MagicMock()
        tpex_mgr.headers = {}

        mock_resp_tpex = MagicMock()
        mock_resp_tpex.status_code = 200
        mock_resp_tpex.json.return_value = {"tables": [{"data": []}]}

        with patch("stock_Django.stock_investor_tpex.safe_http_post", return_value=mock_resp_tpex), \
             patch("stock_Django.stock_investor_tpex.safe_http_get", return_value=mock_resp_tpex), \
             patch("stock_Django.stock_investor_tpex.TPExInvestorSeleniumManager") as mock_tpex_sel:
            ok = tpex_mgr.update_single_day(date(2026, 12, 3))
            self.assertFalse(ok)
            mock_tpex_sel.assert_not_called()

    def test_tc03_refresh_api_csrf_and_cooldown_lock(self):
        """TC-03: 驗證手動更新 API 強制檢查 CSRF Token、5 分鐘冷卻防連點及前端 disabled 鎖定。"""
        from stock_Django import data_freshness

        data_freshness._investor_cooldown.pop("TW_ALL", None)
        data_freshness._refresh_status.pop("TW_ALL", None)

        csrf_client = Client(enforce_csrf_checks=True)
        # 1. 未帶 CSRF Token 送出 POST -> 403
        resp_forbidden = csrf_client.post(reverse("chips_refresh_tw"))
        self.assertEqual(resp_forbidden.status_code, 403)

        # 2. 載入 /chips/ 取得 CSRF Cookie 並檢查前端按鈕防連點程式碼
        with patch("stock_Django.mySQL_OP.OP_Fun.get_latest_investor_data", return_value=pd.DataFrame()):
            resp_page = csrf_client.get(reverse("chips"))
        self.assertEqual(resp_page.status_code, 200)
        html = resp_page.content.decode("utf-8")
        self.assertIn("id=\"btn-refresh-tw-chips\"", html)
        self.assertIn("btn.disabled = true", html)
        csrf_token = csrf_client.cookies["csrftoken"].value

        # 3. 連續快速點擊 3 次：第 1 次啟動背景執行緒 (200)，第 2、3 次觸發冷卻保護 (429)
        with patch("threading.Thread") as mock_thread:
            r1 = csrf_client.post(reverse("chips_refresh_tw"), HTTP_X_CSRFTOKEN=csrf_token)
            r2 = csrf_client.post(reverse("chips_refresh_tw"), HTTP_X_CSRFTOKEN=csrf_token)
            r3 = csrf_client.post(reverse("chips_refresh_tw"), HTTP_X_CSRFTOKEN=csrf_token)
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 429)
            self.assertEqual(r3.status_code, 429)
            self.assertEqual(mock_thread.call_count, 1)

        data_freshness._investor_cooldown.pop("TW_ALL", None)

    def test_tc04_broker_branch_big5_corrupt_bytes_defense(self):
        """TC-04: 遠端 HTML 含異常 Big5 亂碼位元組時，透過 errors='replace' 正常解析不崩潰。"""
        from stock_Django.broker_branch_service import BrokerBranchService

        svc = BrokerBranchService.__new__(BrokerBranchService)
        svc.sql = MagicMock()

        sample_html = """
        <html><body>
        <div>最後更新日：115/12/02</div>
        <table>
            <tr>
                <td>買超券商</td><td>買進</td><td>賣出</td><td>買超</td><td>佔成交比重</td>
                <td>賣超券商</td><td>買進</td><td>賣出</td><td>賣超</td><td>佔成交比重</td>
            </tr>
            <tr>
                <td>凱基-台北</td><td>2,731</td><td>759</td><td>1,972</td><td>6.62%</td>
                <td>摩根大通</td><td>200</td><td>1,800</td><td>1,600</td><td>5.10%</td>
            </tr>
            <tr>
                <td>平均買超成本</td><td>1,055.50</td><td>平均賣超成本</td><td>1,060.25</td>
                <td></td><td></td><td></td><td></td><td></td><td></td>
            </tr>
        </table>
        </body></html>
        """
        corrupted_bytes = b"\xff\xfe\x81" + sample_html.encode("big5") + b"\x80\xff"
        report_dt, rows = svc.parse_zco_html(corrupted_bytes, "2330", days_window=1, fallback_price=1050.0)

        self.assertEqual(report_dt, "2026-12-02")
        self.assertEqual(len(rows), 2)
        buy_row = next(r for r in rows if r["side"] == "BUY")
        sell_row = next(r for r in rows if r["side"] == "SELL")
        self.assertEqual(buy_row["branch_name"], "凱基-台北")
        self.assertEqual(buy_row["net_lots"], 1972)
        self.assertEqual(buy_row["branch_type"], "隔日沖主力")
        self.assertIsNotNone(buy_row["alert_msg"])
        self.assertEqual(buy_row["avg_cost"], 1055.5)
        self.assertEqual(sell_row["branch_name"], "摩根大通")
        self.assertEqual(sell_row["net_lots"], -1600)
        self.assertEqual(sell_row["branch_type"], "外資波段")

    def test_resolve_is_otc_prevents_prefix_misclassification(self):
        """驗證 4755.TW (sii 上市) 不再因字首 '4' 被誤判為上櫃，且 6488 (otc) 正確識別為上櫃。"""
        from stock_Django.data_freshness import resolve_is_otc

        mock_engine = MagicMock()
        mock_conn = MagicMock()
        mock_engine.connect.return_value.__enter__.return_value = mock_conn

        mock_conn.execute.return_value.fetchone.return_value = ("sii",)
        self.assertFalse(resolve_is_otc(mock_engine, "4755.TW"))

        mock_conn.execute.return_value.fetchone.return_value = ("otc",)
        self.assertTrue(resolve_is_otc(mock_engine, "6488"))
        self.assertTrue(resolve_is_otc(mock_engine, "8069.TWO"))

    def test_shareholder_distribution_and_branches_api_clean_suffix(self):
        """驗證集保與關鍵分點 API 正確清洗 .TWO / .TW 後綴並回傳真實服務結構。"""
        client = Client()
        fake_hist = [
            {"date": "2026-11-13", "large_pct": 86.1, "small_pct": 13.9, "total_shareholders": 1200000},
            {"date": "2026-11-20", "large_pct": 86.5, "small_pct": 13.5, "total_shareholders": 1195000},
            {"date": "2026-11-27", "large_pct": 86.9, "small_pct": 13.1, "total_shareholders": 1190000},
        ]
        with patch("stock_Django.stock_distribution_downloader.TDCCDistributionManager.get_or_fetch_history", return_value=fake_hist) as m_tdcc:
            resp = client.get(reverse("api_shareholder_distribution"), {"ticker": "6488.TWO"})
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertEqual(payload["ticker"], "6488")
            self.assertEqual(payload["consec_weeks"], 2)
            self.assertEqual(payload["latest_large_pct"], 86.9)
            m_tdcc.assert_called_once_with("6488", weeks=12)

    def test_eval01_container_no_chrome_selenium_defense(self):
        """Evaluator 測試案例一：無 Chrome binary 容器環境中 _is_selenium_available() 回傳 False 並平滑降級。"""
        from stock_Django.stock_investor import StockInvestorManager
        from stock_Django.stock_investor_tpex import TPExInvestorManager

        with patch("platform.system", return_value="Linux"), \
             patch("shutil.which", return_value=None), \
             patch("os.path.exists", return_value=False):
            self.assertFalse(StockInvestorManager._is_selenium_available())
            self.assertFalse(TPExInvestorManager._is_selenium_available())

            # 當 HTTP API 失敗 (非 200) 且容器無 Chrome 時，不應拋出 WebDriverException
            twse_mgr = StockInvestorManager.__new__(StockInvestorManager)
            twse_mgr.sql = MagicMock()
            twse_mgr.url = "https://www.twse.com.tw/zh/trading/foreign/t86.html"
            with patch.object(twse_mgr, "_fetch_via_twse_api", return_value=None), \
                 patch.object(twse_mgr, "get_last_date", return_value=date(2026, 12, 2)), \
                 patch.object(twse_mgr, "backfill_twse_to_investor_tw", return_value=0), \
                 patch("stock_Django.stock_investor.webdriver.Chrome") as mock_chrome:
                twse_mgr.update_investor_data()
                mock_chrome.assert_not_called()

            tpex_mgr = TPExInvestorManager.__new__(TPExInvestorManager)
            tpex_mgr.sql = MagicMock()
            tpex_mgr.headers = {}
            bad_resp = MagicMock(status_code=503)
            with patch("stock_Django.stock_investor_tpex.safe_http_post", return_value=bad_resp), \
                 patch("stock_Django.stock_investor_tpex.safe_http_get", return_value=bad_resp), \
                 patch("stock_Django.stock_investor_tpex.TPExInvestorSeleniumManager") as mock_tpex_sel:
                self.assertFalse(tpex_mgr.update_single_day(date(2026, 12, 3)))
                mock_tpex_sel.assert_not_called()

    def test_eval02_chunked_query_over_100_days_no_truncation(self):
        """Evaluator 測試案例二：查詢跨越 120 個交易日時，自動切分為 50+50+20 三批查詢且無任何列被截斷。"""
        from stock_Django.mySQL_OP import OP_Fun

        base_dt = date(2026, 12, 4)
        dates_120 = [(base_dt - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(120)]
        batch_lengths = []

        def fake_read_sql(sql_obj, con=None, params=None, **kwargs):
            batch = list(params.get("dates") or [])
            if "stock_investor_tw" in str(sql_obj):
                batch_lengths.append(len(batch))
                return pd.DataFrame([
                    {
                        "date": d,
                        "number": "2330",
                        "name": "台積電",
                        "foreign_net": 100,
                        "trust_net": 50,
                        "dealer_net": 10,
                        "total_net": 160,
                    }
                    for d in batch
                ])
            return pd.DataFrame()

        sql_op = OP_Fun.__new__(OP_Fun)
        sql_op.engine = MagicMock()
        with patch("stock_Django.mySQL_OP.pd.read_sql", side_effect=fake_read_sql):
            merged = sql_op.get_latest_investor_data(days=120, target_dates=dates_120, chunk_size=50)

        self.assertEqual(batch_lengths, [50, 50, 20])
        self.assertEqual(len(merged), 120)

    def test_eval03_redis_15s_transitional_ttl_and_cache_invalidation(self):
        """Evaluator 測試案例三：trigger_refresh_if_stale 阻擋重複請求，且 invalidate_chip_caches 清除 Redis 快取。"""
        from django.core.cache import cache
        from stock_Django import data_freshness

        ticker = "2330.TW"
        data_freshness._investor_cooldown.pop(ticker, None)
        data_freshness._refresh_status.pop(ticker, None)
        rc = data_freshness._get_redis_client()
        if rc is not None:
            rc.delete(f"freshness:cooldown:{ticker}")

        cache.set("stock_data_2330.TW_10", {"stale": True}, 15)
        cache.set("industry_flow_10_0.50_0.30_0.20", {"stale": True}, 600)

        with patch("stock_Django.data_freshness.check_ohlcv_freshness", return_value=(True, "2026-12-04")), \
             patch("stock_Django.data_freshness.check_investor_freshness", return_value=(False, "2026-06-05")), \
             patch("threading.Thread") as mock_thread:
            first_trigger = data_freshness.trigger_refresh_if_stale(ticker, True, MagicMock())
            second_trigger = data_freshness.trigger_refresh_if_stale(ticker, True, MagicMock())
            self.assertTrue(first_trigger)
            self.assertFalse(second_trigger)
            self.assertEqual(mock_thread.call_count, 1)

        data_freshness.invalidate_chip_caches(ticker)
        self.assertIsNone(cache.get("stock_data_2330.TW_10"))
        self.assertIsNone(cache.get("industry_flow_10_0.50_0.30_0.20"))

        data_freshness._investor_cooldown.pop(ticker, None)
        data_freshness._refresh_status.pop(ticker, None)

    def test_eval04_json_decimal_and_nan_sanitization(self):
        """驗證 views._sanitize_json_payload 將 Decimal、date 與 NaN/Inf 安全轉為標準 JSON 數值與字串。"""
        from decimal import Decimal
        import json
        from institutional_chips.views import _sanitize_json_payload

        raw = {
            "price": Decimal("1055.50"),
            "nan_val": float("nan"),
            "inf_val": Decimal("Infinity"),
            "report_date": date(2026, 12, 4),
            "nested": [Decimal("12.34"), float("-inf")],
        }
        cleaned = _sanitize_json_payload(raw)
        encoded = json.dumps(cleaned, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["price"], 1055.5)
        self.assertEqual(decoded["nan_val"], 0.0)
        self.assertEqual(decoded["inf_val"], 0.0)
        self.assertEqual(decoded["report_date"], "2026-12-04")
        self.assertEqual(decoded["nested"], [12.34, 0.0])

    def test_eval05_single_ticker_fast_query_and_close_rounding(self):
        """Evaluator Test Case 1: 單股查詢 (ticker='2330', days=30) 僅掃描該股且 close 精確至小數點後兩位無 NaN。"""
        import time as _time
        from stock_Django.mySQL_OP import OP_Fun

        captured_params = []

        def fake_read_sql(sql_obj, con=None, params=None, **kwargs):
            captured_params.append((str(sql_obj), dict(params or {})))
            if "DISTINCT date" in str(sql_obj):
                return pd.DataFrame({"date": ["2026-12-04", "2026-12-03"]})
            return pd.DataFrame([
                {"date": "2026-12-04", "number": "2330", "name": "台積電", "foreign_net": 1000, "trust_net": 200, "dealer_net": 50, "total_net": 1250},
                {"date": "2026-12-03", "number": "2330", "name": "台積電", "foreign_net": 800, "trust_net": 100, "dealer_net": 0, "total_net": 900},
            ])

        sql_op = OP_Fun.__new__(OP_Fun)
        sql_op.engine = MagicMock()
        t0 = _time.perf_counter()
        with patch("stock_Django.mySQL_OP.pd.read_sql", side_effect=fake_read_sql):
            df_single = sql_op.get_latest_investor_data(days=30, ticker="2330.TW")
        elapsed = _time.perf_counter() - t0

        self.assertLess(elapsed, 0.5)
        self.assertEqual(len(df_single), 2)
        # 確認包含 number = :num 參數且當新表已覆蓋該 2 日時不再補查舊表 stock_investor
        chunk_calls = [s for s, p in captured_params if "WHERE date IN" in s]
        self.assertEqual(len(chunk_calls), 1)
        self.assertIn("number = :num", chunk_calls[0])

        # 驗證 api_chip_deconstruction 對浮點尾差與異常空值之 close 四捨五入至 2 位小數且無 NaN
        fake_summary = pd.DataFrame([
            {
                "number": "6505",
                "證券名稱": "台塑化",
                "Close": 85.19999694824219,
                "consec_buys": 3,
                "consec_sells": 0,
                "margin_change": -50,
                "accum_net_flow": 25000.0,
                "industry": "油電燃氣業",
            },
            {
                "number": "2330",
                "證券名稱": "台積電",
                "Close": None,
                "consec_buys": 0,
                "consec_sells": 3,
                "margin_change": 120,
                "accum_net_flow": -50000.0,
                "industry": "半導體業",
            },
        ])
        client = Client()
        with patch("stock_Django.mySQL_OP.OP_Fun.get_industry_investor_summary", return_value=fake_summary):
            resp = client.get(reverse("api_chip_deconstruction"))
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["strong_hands"][0]["close"], 85.2)
        self.assertEqual(body["weak_hands_warning"][0]["close"], 0.0)

    def test_eval06_date_coverage_1200_threshold_skip_and_fallback(self):
        """Evaluator Test Case 2: 當日筆數 >= 1200 自動略過舊表查詢；< 1200 自動觸發舊表補查；且 Redis 快取 payload 嚴格 JSON 相容。"""
        import json
        from decimal import Decimal
        from stock_Django.mySQL_OP import OP_Fun

        queried_tables = []

        def fake_read_sql_covered(sql_obj, con=None, params=None, **kwargs):
            s = str(sql_obj)
            queried_tables.append((s, list((params or {}).get("dates") or [])))
            if "stock_investor_tw" in s:
                rows_ok = [
                    {"date": "2026-12-04", "number": f"{1000 + i}", "name": "測試", "foreign_net": Decimal("10"), "trust_net": 0, "dealer_net": 0, "total_net": 10}
                    for i in range(1205)
                ]
                rows_sparse = [
                    {"date": "2026-06-05", "number": "6488", "name": "環球晶", "foreign_net": 50, "trust_net": 0, "dealer_net": 0, "total_net": 50}
                ]
                return pd.DataFrame(rows_ok + rows_sparse)
            return pd.DataFrame([
                {
                    "date": "2026-06-05",
                    "number": "2330",
                    "證券名稱": "台積電",
                    "外陸資買進股數(不含外資自營商)": 100,
                    "外陸資賣出股數(不含外資自營商)": 0,
                    "外陸資買賣超股數(不含外資自營商)": 100,
                    "外資自營商買進股數": 0,
                    "外資自營商賣出股數": 0,
                    "外資自營商買賣超股數": 0,
                    "投信買進股數": 0,
                    "投信賣出股數": 0,
                    "投信買賣超股數": 0,
                    "自營商買賣超股數": 0,
                    "自營商買進股數(自行買賣)": 0,
                    "自營商賣出股數(自行買賣)": 0,
                    "自營商買賣超股數(自行買賣)": 0,
                    "自營商買進股數(避險)": 0,
                    "自營商賣出股數(避險)": 0,
                    "自營商買賣超股數(避險)": 0,
                    "三大法人買賣超股數": 100,
                }
            ])

        sql_op = OP_Fun.__new__(OP_Fun)
        sql_op.engine = MagicMock()
        with patch("stock_Django.mySQL_OP.pd.read_sql", side_effect=fake_read_sql_covered):
            merged = sql_op.get_latest_investor_data(
                days=2,
                target_dates=["2026-12-04", "2026-06-05"],
                min_daily_coverage=1200,
            )

        # 舊表 stock_investor 僅應被查詢未達 1200 筆門檻之 '2026-06-05'，略過已達 1205 筆之 '2026-12-04'
        old_calls = [dts for s, dts in queried_tables if "`stock_investor`" in s]
        self.assertEqual(old_calls, [["2026-06-05"]])
        self.assertIn("2330", merged["number"].tolist())

        # 驗證 Redis 快取序列化結構嚴格通過 json.dumps(..., allow_nan=False)
        cache_payload = OP_Fun._df_to_cache_payload(merged)
        encoded = json.dumps(cache_payload, allow_nan=False)
        restored = OP_Fun._cache_payload_to_df(json.loads(encoded))
        self.assertEqual(len(restored), len(merged))

    def test_eval07_master_selection_bg_thread_exception_safety_and_chips_ssr_200(self):
        """Evaluator Test Case 3 & 模板驗證：yfinance 背景執行緒逾時不崩潰，且 /chips/ 模板完整渲染 200 無 TemplateSyntaxError。"""
        from valuation.services.master_selection_service import MasterSelectionService

        svc = MasterSelectionService.__new__(MasterSelectionService)
        svc.op = MagicMock()
        mock_conn = MagicMock()
        svc.op.engine.connect.return_value.__enter__.return_value = mock_conn
        mock_conn.execute.return_value.fetchall.return_value = []

        with patch("yfinance.Ticker", side_effect=TimeoutError("Simulated Yahoo Finance network timeout")):
            # 刻意讓 yfinance 拋出 TimeoutError，驗證背景函式安全捕捉不拋出未處理例外
            svc._enrich_us_metadata_background(["AAPL", "META"])

        # 驗證 /chips/ 主頁面真實渲染 index.html (含 known_institutions 迴圈) 回傳 HTTP 200 且無未解析之 '{{' 殘留
        client = Client()
        with patch("stock_Django.mySQL_OP.OP_Fun.get_latest_investor_data", return_value=pd.DataFrame()):
            resp = client.get(reverse("chips"))
        self.assertEqual(resp.status_code, 200)
        rendered_html = resp.content.decode("utf-8")
        self.assertIn('id="chipsInstitutionSelector"', rendered_html)
        self.assertNotIn("current_cik==cik", rendered_html)
        self.assertNotIn("inst.name_zh }}", rendered_html)
