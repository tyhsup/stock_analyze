import json
from datetime import date
from unittest.mock import MagicMock, patch
from django.test import TestCase
from market_data.models import MacroTW
from market_data.management.commands.update_macro_data import Command as MacroCommand


class MacroTWUpdateTests(TestCase):
    """驗證台灣總經管線：EF01M01[2] 準備貨幣取代 EF11M01、端點隔離容錯與主計總處 GDP 自動校正。"""

    def test_tw_macro_isolation_reserve_money_discount_and_dgbas_gdp_correction(self):
        # 預置錯誤 saar 數值 (9.64%) 模擬過往 _init_tw_historical_metrics 殘留，應自動被真實 yoy (13.31%) 校正
        MacroTW.objects.create(date=date(2026, 4, 1), metric="TW_GDP_YOY", value=9.64)

        dgbas_html = (
            '\ufeff<html><script>'
            'var s = {"Title":"經濟成長率(yoy)","Type":1,"Unit":"(%)","data":['
            '{"Date":"2026/9/30","Value":"\u3000１４．３９\u3000","Title":"１１５年第３季","Title_2":"115年第3季初步統計"},'
            '{"Date":"2026/6/30","Value":"13.31","Title":"115年第2季","Title_2":"115年第2季"},'
            '{"Date":"2026/3/31","Value":"15.44","Title":"115年第1季","Title_2":"115年第1季"}'
            ']};'
            'var sa = {"Title":"經濟成長率(saar)","data":[{"Date":"2026/6/30","Value":"9.64","Title":"115年第2季"}]};'
            '</script></html>'
        ).encode("utf-8")

        def fake_safe_get(url, **kwargs):
            resp = MagicMock(status_code=200)
            resp.raise_for_status.return_value = None
            if "FileName=EF15M01" in url:
                # 刻意模擬某單一 CBC 端點故障，不應阻斷後方 EF01M01 與 EG2AM01
                raise RuntimeError("Simulated EF15M01 outage")
            if "FileName=EF01M01" in url:
                row = ["2026M11", "76245", "6.03", "76923", "5.07"]
                resp.content = json.dumps({"data": {"dataSets": [row]}}).encode("utf-8")
                return resp
            if "FileName=EG2AM01" in url:
                row = ["2026M11", "2.000", "2.375", "-"]
                resp.content = json.dumps({"data": {"dataSets": [row]}}).encode("utf-8")
                return resp
            if "FileName=" in url:
                # 測試短陣列不會造成 IndexError
                resp.content = json.dumps({"data": {"dataSets": [["2026M11", "-"]]}}).encode("utf-8")
                return resp
            if "Point.aspx" in url:
                resp.content = dgbas_html
                return resp
            resp.content = "<html></html>".encode("utf-8")
            return resp

        cmd = MacroCommand()
        with patch("market_data.management.commands.update_macro_data.safe_http_get", side_effect=fake_safe_get):
            updated_count = cmd._fetch_tw_data()

        self.assertGreater(updated_count, 0)
        disc = MacroTW.objects.get(date=date(2026, 11, 1), metric="TW_DISCOUNT_RATE")
        self.assertAlmostEqual(float(disc.value), 2.0, places=4)
        rm = MacroTW.objects.get(date=date(2026, 11, 1), metric="TW_RESERVE_MONEY_YOY")
        self.assertAlmostEqual(float(rm.value), 6.03, places=4)
        gdp_q2 = MacroTW.objects.get(date=date(2026, 4, 1), metric="TW_GDP_YOY")
        gdp_q3 = MacroTW.objects.get(date=date(2026, 7, 1), metric="TW_GDP_YOY")
        self.assertAlmostEqual(float(gdp_q2.value), 13.31, places=4)
        self.assertAlmostEqual(float(gdp_q3.value), 14.39, places=4)

