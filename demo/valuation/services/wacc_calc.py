import logging
from sqlalchemy import text
from stock_Django.mySQL_OP import OP_Fun
from valuation.services.financial_data import (
    query_shares_outstanding_from_db,
    query_interest_bearing_debt_from_db,
)
from valuation.services.wacc_guardrail import (
    WACCGuardrail,
    DEFAULT_TW_RISK_FREE_RATE,
    DEFAULT_US_RISK_FREE_RATE,
)

logger = logging.getLogger(__name__)


class WACCCalculator:
    def __init__(self, ticker_symbol):
        # 判斷市場 (邏輯：包含 .TW 或 純數字 為台灣，否則為美國)
        temp_symbol = ticker_symbol.upper()
        if ".TW" in temp_symbol or ".TWO" in temp_symbol or temp_symbol.isdigit():
            # 台灣市場
            self.market = 'tw'
            self.symbol = temp_symbol.replace(".TW", "").replace(".TWO", "")
            if ".TWO" in temp_symbol:
                self.ticker_symbol = f"{self.symbol}.TWO"
            else:
                self.ticker_symbol = f"{self.symbol}.TW"
        else:
            # 美國市場
            self.market = 'us'
            self.symbol = temp_symbol
            self.ticker_symbol = temp_symbol

        self.op = OP_Fun()
        self.info = self._get_info_from_local()

    def _get_info_from_local(self):
        """從本地資料庫獲取市值與純附息債務等關鍵數據"""
        logger.info(f"Fetching WACC market data for {self.symbol} from local DB...")

        # 1. 獲取最新股價 (stock_cost 使用帶有 .TW / .TWO 的完整代碼)
        price_table = "stock_cost" if self.market == 'tw' else "stock_cost_us"
        query_price = text(f"SELECT Close FROM {price_table} WHERE number = :symbol ORDER BY Date DESC LIMIT 1")

        info = {
            'beta': 1.0,
            'marketCap': None,
            'totalDebt': 0.0,
            'currency': 'TWD' if self.market == 'tw' else 'USD',
            'currentPrice': 0.0,
            'sharesOutstanding': 100e6
        }

        try:
            with self.op.engine.connect() as conn:
                p_row = conn.execute(query_price, {"symbol": self.ticker_symbol}).fetchone()
                if p_row and p_row[0] is not None:
                    info['currentPrice'] = float(p_row[0])

                shares = query_shares_outstanding_from_db(conn, self.symbol, self.market)
                if shares and shares > 0:
                    info['sharesOutstanding'] = float(shares)

                debt = query_interest_bearing_debt_from_db(conn, self.symbol, self.market)
                if debt and debt > 0:
                    info['totalDebt'] = float(debt)

                if info['currentPrice'] > 0:
                    info['marketCap'] = info['currentPrice'] * info['sharesOutstanding']

        except Exception as e:
            logger.error(f"Error fetching local WACC data for {self.symbol}: {e}")

        # 保底市值
        if info['marketCap'] is None:
            info['marketCap'] = 10e9

        return info

    def get_risk_free_rate(self) -> float:
        """依據市場區分動態無風險利率：台股採台灣 1.75% 基準，美股優先讀取 macro_data_us.US_10Y_BOND 並以 4.2% 保底。"""
        if self.market == 'tw':
            validated_rf, _, _ = WACCGuardrail.validate_rf(DEFAULT_TW_RISK_FREE_RATE, market='tw')
            return float(validated_rf)

        rf_val = DEFAULT_US_RISK_FREE_RATE
        try:
            with self.op.engine.connect() as conn:
                row = conn.execute(
                    text("SELECT value FROM macro_data_us WHERE metric = 'US_10Y_BOND' ORDER BY date DESC LIMIT 1")
                ).fetchone()
                if row and row[0] is not None:
                    raw = float(row[0])
                    if raw > 0:
                        rf_val = (raw / 100.0) if raw > 0.5 else raw
        except Exception as e:
            logger.debug(f"US risk-free rate DB lookup fallback to default: {e}")

        validated_rf, _, _ = WACCGuardrail.validate_rf(rf_val, market='us')
        return float(validated_rf)

    def calculate_cost_of_equity(self):
        rf = self.get_risk_free_rate()
        beta = self.info.get('beta', 1.0)
        return rf + (beta * 0.055) # CAPM (ERP = 5.5%)

    def calculate_cost_of_debt(self):
        """從本地數據庫估算債務成本"""
        total_debt = self.info.get('totalDebt', 0)
        fin_table = f"financial_raw_{self.market}"
        
        # 嘗試抓取利息支出 (Interest Expense)
        if self.market == 'tw':
            query_int = text(f"SELECT amount FROM {fin_table} WHERE symbol = :symbol AND statement_type = 'IS' AND (item_name LIKE '%%利息支出%%' OR item_name LIKE '%%InterestExpense%%') ORDER BY year DESC, quarter DESC LIMIT 1")
        else:
            query_int = text(f"SELECT amount FROM {fin_table} WHERE symbol = :symbol AND item_name LIKE '%%InterestExpense%%' ORDER BY year DESC, quarter DESC LIMIT 1")
            
        try:
            with self.op.engine.connect() as conn:
                int_row = conn.execute(query_int, {"symbol": self.symbol}).fetchone()
                if int_row and total_debt > 0:
                    interest = abs(float(int_row[0]))
                    if self.market == 'tw': interest *= 1000
                    rd = interest / total_debt
                    if 0.01 < rd < 0.20:
                        return rd
        except: pass
        
        return 0.045 # 預設值

    def calculate_wacc(self, custom_tax_rate=0.21, wacc_premium=0.0):
        try:
            float_premium = float(wacc_premium)
        except (ValueError, TypeError):
            float_premium = 0.0

        # 防禦性數量級轉換：若數值 >= 0.05 或 <= -0.05 (例如 1.5 或 -0.5)，代表輸入為百分比，轉為小數 (0.015 或 -0.005)
        premium_decimal = float_premium / 100.0 if abs(float_premium) >= 0.05 else float_premium

        mcap = self.info.get('marketCap', 10e9)
        debt = self.info.get('totalDebt', 0)
        v = mcap + debt
        
        if v <= 0:
            return {
                "WACC": 0.08 + premium_decimal, 
                "Cost of Debt (Rd)": 0.045,
                "Base WACC": 0.08,
                "WACC Premium": premium_decimal,
                "WACC Premium Pct": float_premium if abs(float_premium) >= 0.05 else float_premium * 100.0
            }

        re = self.calculate_cost_of_equity()
        rd = self.calculate_cost_of_debt()
        base_wacc = (mcap/v * re) + (debt/v * rd * (1 - custom_tax_rate))
        raw_wacc = base_wacc + premium_decimal
        
        # Phase 6: 調用 WACCGuardrail 執行異常值防護閥檢驗與 Clamp 截斷
        from valuation.services.wacc_guardrail import WACCGuardrail
        rf = self.get_risk_free_rate()
        guardrail_res = WACCGuardrail.validate_and_clamp(
            raw_wacc=raw_wacc,
            base_wacc=base_wacc,
            rf=rf,
            market=self.market
        )
        
        return {
            "WACC": guardrail_res.wacc,
            "Raw WACC": guardrail_res.raw_wacc,
            "Cost of Debt (Rd)": rd, 
            "Base WACC": guardrail_res.base_wacc, 
            "WACC Premium": premium_decimal,
            "WACC Premium Pct": float_premium if abs(float_premium) >= 0.05 else float_premium * 100.0,
            "is_flagged": guardrail_res.is_flagged,
            "flag_reasons": guardrail_res.flag_reasons,
            "is_clamped": guardrail_res.is_clamped,
            "fallback_used": guardrail_res.fallback_used,
            "risk_free_rate": guardrail_res.rf,
            "wacc_guardrail": guardrail_res.to_dict()
        }
