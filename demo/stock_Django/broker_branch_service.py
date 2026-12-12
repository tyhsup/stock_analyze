# -*- coding: utf-8 -*-
"""
台股關鍵券商分點進出與主力買賣成本服務模組 (Broker Branch Service)
提供多節點公開分點明細擷取、Big5 編碼容錯解析、分點屬性標註與 MySQL 本地快取持久化。
"""

import logging
import random
import re
import time
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import requests
import urllib3
from bs4 import BeautifulSoup
from sqlalchemy import text

try:
    from . import mySQL_OP
except ImportError:
    import mySQL_OP

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/124.0.0.0 Safari/537.36",
]

ZCO_PORTAL_BASES = [
    "https://fubon-ebrokerdj.fbs.com.tw",
    "https://jdata.yuanta.com.tw",
    "https://5850web.moneydj.com",
]

# 台灣市場常見隔日沖分點與外資分點知識字典
DAY_TRADE_BRANCH_KEYWORDS = (
    "凱基-台北", "凱基台北", "富邦-建國", "富邦建國", "元大-土城永寧",
    "凱基-松山", "凱基-虎尾", "富邦-嘉義", "元富-城中", "群益金鼎-大安",
    "華南永昌", "永豐金-匯立", "統一-敦南", "國票-敦北",
)
FOREIGN_BRANCH_KEYWORDS = (
    "摩根大通", "美商高盛", "台灣摩根士丹利", "摩根士丹利", "新加坡商瑞銀",
    "美林", "港商麥格理", "港商野村", "法銀巴黎", "大和國泰", "花旗環球",
    "港商匯豐", "瑞士信貸", "港商德意志",
)


class BrokerBranchService:
    """管理台股個股關鍵券商分點之資料庫查詢、多節點備援擷取與快取更新。"""

    def __init__(self) -> None:
        self.sql = mySQL_OP.OP_Fun()
        self.init_table()

    def init_table(self) -> None:
        """
        建立 stock_broker_branches 資料表（若不存在）。

        SQL 查詢邏輯：
        使用 CREATE TABLE IF NOT EXISTS 建立分點買賣超明細表與唯一索引，零破壞既有資料表。
        """
        ddl = """
        CREATE TABLE IF NOT EXISTS `stock_broker_branches` (
            `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
            `report_date` DATE NOT NULL,
            `number` VARCHAR(20) NOT NULL,
            `days_window` INT NOT NULL DEFAULT 1,
            `side` VARCHAR(10) NOT NULL,
            `rank_no` INT NOT NULL DEFAULT 1,
            `branch_name` VARCHAR(100) NOT NULL,
            `buy_lots` INT NOT NULL DEFAULT 0,
            `sell_lots` INT NOT NULL DEFAULT 0,
            `net_lots` INT NOT NULL DEFAULT 0,
            `pct_volume` DECIMAL(8, 4) NOT NULL DEFAULT 0.0000,
            `avg_cost` DECIMAL(18, 4) NOT NULL DEFAULT 0.0000,
            `branch_type` VARCHAR(40) NOT NULL DEFAULT '',
            `alert_msg` VARCHAR(120) DEFAULT NULL,
            `updated_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            UNIQUE KEY `uk_broker_branch` (`report_date`, `number`, `days_window`, `side`, `branch_name`),
            INDEX `idx_broker_lookup` (`number`, `days_window`, `report_date`)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
        try:
            with self.sql.engine.begin() as conn:
                conn.execute(text(ddl))
        except Exception as e:
            logger.error(f"初始化 stock_broker_branches 資料表失敗: {e}")

    @staticmethod
    def clean_symbol(ticker: str) -> str:
        """依正確順序清除 .TWO 與 .TW 後綴。"""
        return str(ticker or "").strip().upper().replace(".TWO", "").replace(".TW", "").strip()

    @staticmethod
    def _clean_int(val: Any) -> int:
        s = str(val or "").strip().replace(",", "").replace("+", "")
        if not s or s in ("--", "-", "N/A"):
            return 0
        try:
            return int(float(s))
        except ValueError:
            return 0

    @staticmethod
    def _clean_float(val: Any) -> float:
        s = str(val or "").strip().replace(",", "").replace("%", "").replace("+", "")
        if not s or s in ("--", "-", "N/A"):
            return 0.0
        try:
            return float(s)
        except ValueError:
            return 0.0

    @classmethod
    def classify_branch(cls, branch_name: str, net_lots: int, pct_volume: float) -> Tuple[str, Optional[str]]:
        """依券商名稱與當期進出比重判別主力操作屬性與風險提示。"""
        name = str(branch_name or "").strip()
        if any(k in name for k in DAY_TRADE_BRANCH_KEYWORDS):
            if net_lots > 0 and pct_volume >= 2.0:
                return "隔日沖主力", "隔日沖分點高佔比買進，留意次日開高倒貨賣壓"
            if net_lots < 0:
                return "隔日沖主力", "隔日沖分點短線獲利調節出脫"
            return "隔日沖主力", None

        if any(k in name for k in FOREIGN_BRANCH_KEYWORDS):
            return "外資波段", None

        if pct_volume >= 3.5:
            return "關鍵主力波段", None
        return "本土短線分點", None

    def get_latest_close_price(self, symbol: str) -> float:
        """
        自本地 stock_cost 查詢指定台股最新收盤價。

        SQL 查詢邏輯：
        以參數化 IN 查詢同時匹配純代號、.TW 與 .TWO 格式並依日期降序取最新一筆。
        """
        clean = self.clean_symbol(symbol)
        if not clean:
            return 0.0
        try:
            with self.sql.engine.connect() as conn:
                row = conn.execute(
                    text("""
                        SELECT Close
                        FROM stock_cost
                        WHERE number IN (:s1, :s2, :s3)
                        ORDER BY Date DESC
                        LIMIT 1
                    """),
                    {"s1": clean, "s2": f"{clean}.TW", "s3": f"{clean}.TWO"},
                ).fetchone()
                if row and row[0] is not None:
                    return round(float(row[0]), 2)
        except Exception as e:
            logger.warning(f"查詢 {clean} 最新收盤價失敗: {e}")
        return 0.0

    @staticmethod
    def _days_to_zco_code(days: int) -> int:
        """將查詢天數映射至 ZCO 區間代碼 (1:1日, 2:5日, 3:10日, 4:20日)。"""
        if days <= 1:
            return 1
        if days <= 5:
            return 2
        if days <= 10:
            return 3
        return 4

    def parse_zco_html(self, raw_bytes: bytes, symbol: str, days_window: int, fallback_price: float = 0.0) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        """
        解析 ZCO 券商分點進出 HTML 位元組內容（內建 Big5 errors='replace' Unicode 防禦，對應 TC-04）。

        Returns:
            Tuple[Optional[str], List[Dict[str, Any]]]: (報告日期 YYYY-MM-DD, 分點紀錄清單)
        """
        if not raw_bytes:
            return None, []

        html_text = raw_bytes.decode("big5", errors="replace")
        if "買超券商" not in html_text and "賣超券商" not in html_text:
            html_text_utf8 = raw_bytes.decode("utf-8", errors="replace")
            if "買超券商" in html_text_utf8 or "賣超券商" in html_text_utf8:
                html_text = html_text_utf8
            else:
                return None, []

        soup = BeautifulSoup(html_text, "lxml")
        plain_text = soup.get_text(" ", strip=True)

        report_date_str = date.today().strftime("%Y-%m-%d")
        m_date = re.search(r"最後更新日[：:]\s*(\d{3,4})[/-](\d{1,2})[/-](\d{1,2})", plain_text)
        if m_date:
            yr = int(m_date.group(1))
            if yr < 1911:
                yr += 1911
            report_date_str = f"{yr:04d}-{int(m_date.group(2)):02d}-{int(m_date.group(3)):02d}"

        avg_buy_cost = fallback_price
        avg_sell_cost = fallback_price
        m_buy_cost = re.search(r"平均買超成本\s*([0-9,]+(?:\.[0-9]+)?)", plain_text)
        m_sell_cost = re.search(r"平均賣超成本\s*([0-9,]+(?:\.[0-9]+)?)", plain_text)
        if m_buy_cost:
            avg_buy_cost = self._clean_float(m_buy_cost.group(1)) or fallback_price
        if m_sell_cost:
            avg_sell_cost = self._clean_float(m_sell_cost.group(1)) or fallback_price

        buyers: List[Dict[str, Any]] = []
        sellers: List[Dict[str, Any]] = []

        header_seen = False
        for tr in soup.find_all("tr"):
            try:
                tds = [td.get_text(strip=True).replace("\u3000", "").strip() for td in tr.find_all("td")]
                if len(tds) < 10:
                    continue
                if tds[0] == "買超券商" and tds[5] == "賣超券商":
                    header_seen = True
                    continue
                if not header_seen:
                    continue
                if "合計" in tds[0] or "平均" in tds[0]:
                    break

                b_name = tds[0]
                if b_name and b_name not in ("--", "-"):
                    b_in = self._clean_int(tds[1])
                    b_out = self._clean_int(tds[2])
                    b_net = abs(self._clean_int(tds[3]))
                    b_pct = self._clean_float(tds[4])
                    if b_net > 0 or b_in > 0:
                        b_type, b_alert = self.classify_branch(b_name, b_net, b_pct)
                        buyers.append({
                            "report_date": report_date_str,
                            "number": symbol,
                            "days_window": days_window,
                            "side": "BUY",
                            "rank_no": len(buyers) + 1,
                            "branch_name": b_name[:100],
                            "buy_lots": b_in,
                            "sell_lots": b_out,
                            "net_lots": b_net,
                            "pct_volume": round(b_pct, 4),
                            "avg_cost": round(avg_buy_cost, 2),
                            "branch_type": b_type,
                            "alert_msg": b_alert,
                        })

                s_name = tds[5]
                if s_name and s_name not in ("--", "-"):
                    s_in = self._clean_int(tds[6])
                    s_out = self._clean_int(tds[7])
                    s_net = -abs(self._clean_int(tds[8]))
                    s_pct = self._clean_float(tds[9])
                    if s_net < 0 or s_out > 0:
                        s_type, s_alert = self.classify_branch(s_name, s_net, s_pct)
                        sellers.append({
                            "report_date": report_date_str,
                            "number": symbol,
                            "days_window": days_window,
                            "side": "SELL",
                            "rank_no": len(sellers) + 1,
                            "branch_name": s_name[:100],
                            "buy_lots": s_in,
                            "sell_lots": s_out,
                            "net_lots": s_net,
                            "pct_volume": round(s_pct, 4),
                            "avg_cost": round(avg_sell_cost, 2),
                            "branch_type": s_type,
                            "alert_msg": s_alert,
                        })
            except (AttributeError, IndexError, ValueError) as parse_err:
                logger.debug(f"解析 {symbol} 分點資料列略過異常: {parse_err}")
                continue

        return report_date_str, (buyers + sellers)

    def fetch_and_cache_branches(self, symbol: str, days: int = 1, current_price: float = 0.0) -> List[Dict[str, Any]]:
        """自公開多節點抓取指定個股分點進出排行（含 2-4 秒禮貌隨機延遲）並寫入 MySQL 快取。"""
        clean = self.clean_symbol(symbol)
        if not clean:
            return []

        norm_days = 1 if days <= 1 else (5 if days <= 5 else (10 if days <= 10 else 20))
        zco_code = self._days_to_zco_code(norm_days)

        for portal in ZCO_PORTAL_BASES:
            url = (
                f"{portal}/z/zc/zco/zco_{clean}.djhtm"
                if zco_code == 1
                else f"{portal}/z/zc/zco/zco.djhtm?a={clean}&b={zco_code}"
            )
            headers = {"User-Agent": random.choice(USER_AGENTS)}
            try:
                time.sleep(random.uniform(2.0, 3.5))
                resp = requests.get(url, headers=headers, timeout=12, verify=False)
                if resp.status_code != 200 or not resp.content:
                    continue

                report_dt, rows = self.parse_zco_html(
                    resp.content, clean, norm_days, fallback_price=current_price
                )
                if rows:
                    self._save_branches_to_db(rows)
                    logger.info(f"[BrokerBranch] 成功自 {portal} 同步 {clean} ({norm_days}日, {report_dt}) 共 {len(rows)} 筆分點紀錄。")
                    return rows
            except Exception as e:
                logger.warning(f"[BrokerBranch] 節點 {portal} 擷取 {clean} 失敗: {e}")
                continue

        return []

    def _save_branches_to_db(self, rows: List[Dict[str, Any]]) -> int:
        """以參數化批次寫入 stock_broker_branches 表。"""
        if not rows:
            return 0
        sql_upsert = text("""
            INSERT INTO `stock_broker_branches` (
                report_date, number, days_window, side, rank_no, branch_name,
                buy_lots, sell_lots, net_lots, pct_volume, avg_cost, branch_type, alert_msg
            ) VALUES (
                :report_date, :number, :days_window, :side, :rank_no, :branch_name,
                :buy_lots, :sell_lots, :net_lots, :pct_volume, :avg_cost, :branch_type, :alert_msg
            )
            ON DUPLICATE KEY UPDATE
                rank_no = VALUES(rank_no),
                buy_lots = VALUES(buy_lots),
                sell_lots = VALUES(sell_lots),
                net_lots = VALUES(net_lots),
                pct_volume = VALUES(pct_volume),
                avg_cost = VALUES(avg_cost),
                branch_type = VALUES(branch_type),
                alert_msg = VALUES(alert_msg)
        """)
        payload = []
        for r in rows:
            payload.append({
                **r,
                "pct_volume": Decimal(str(r.get("pct_volume", 0))),
                "avg_cost": Decimal(str(r.get("avg_cost", 0))),
            })
        with self.sql.engine.begin() as conn:
            conn.execute(sql_upsert, payload)
        return len(payload)

    def get_key_branches(self, ticker: str, days: int = 1, force_refresh: bool = False) -> Dict[str, Any]:
        """
        讀取個股 Top 10 關鍵買賣超分點（前 5 大買超 ＋ 前 5 大賣超）；若本地快取過期或無資料則即時同步。
        """
        clean = self.clean_symbol(ticker)
        norm_days = 1 if days <= 1 else (5 if days <= 5 else (10 if days <= 10 else 20))
        current_price = self.get_latest_close_price(clean)

        db_rows: List[Dict[str, Any]] = []
        latest_report_date: Optional[str] = None

        if not force_refresh:
            try:
                with self.sql.engine.connect() as conn:
                    r_max = conn.execute(
                        text("""
                            SELECT MAX(report_date), MAX(updated_at)
                            FROM stock_broker_branches
                            WHERE number = :num AND days_window = :dw
                        """),
                        {"num": clean, "dw": norm_days},
                    ).fetchone()
                    if r_max and r_max[0]:
                        r_dt = r_max[0] if isinstance(r_max[0], date) else datetime.strptime(str(r_max[0]), "%Y-%m-%d").date()
                        upd_dt = r_max[1]
                        # 若資料報告日距今 <= 1 個工作日，或 6 小時內剛查詢過，直接讀取本地 MySQL 快取
                        recent_enough = (date.today() - r_dt).days <= (3 if date.today().weekday() == 0 else 1)
                        if upd_dt and hasattr(upd_dt, "timestamp"):
                            if (time.time() - upd_dt.timestamp()) < 21600:
                                recent_enough = True
                        if recent_enough:
                            latest_report_date = str(r_dt)
                            fetched = conn.execute(
                                text("""
                                    SELECT branch_name, side, buy_lots, sell_lots, net_lots,
                                           pct_volume, avg_cost, branch_type, alert_msg
                                    FROM stock_broker_branches
                                    WHERE number = :num AND days_window = :dw AND report_date = :rdt
                                    ORDER BY side ASC, rank_no ASC
                                """),
                                {"num": clean, "dw": norm_days, "rdt": latest_report_date},
                            ).fetchall()
                            for row in fetched:
                                db_rows.append({
                                    "branch_name": row[0],
                                    "side": row[1],
                                    "buy_lots": int(row[2] or 0),
                                    "sell_lots": int(row[3] or 0),
                                    "net_lots": int(row[4] or 0),
                                    "pct_volume": float(row[5] or 0.0),
                                    "avg_cost": float(row[6] or 0.0),
                                    "branch_type": row[7] or "分點",
                                    "alert_msg": row[8],
                                })
            except Exception as e:
                logger.warning(f"查詢本地 stock_broker_branches 快取失敗 ({clean}): {e}")

        if not db_rows:
            fresh_rows = self.fetch_and_cache_branches(clean, days=norm_days, current_price=current_price)
            if fresh_rows:
                latest_report_date = fresh_rows[0].get("report_date")
                db_rows = fresh_rows
            else:
                # 降級讀取資料庫歷史最新一期
                try:
                    with self.sql.engine.connect() as conn:
                        r_fb = conn.execute(
                            text("SELECT MAX(report_date) FROM stock_broker_branches WHERE number = :num AND days_window = :dw"),
                            {"num": clean, "dw": norm_days},
                        ).fetchone()
                        if r_fb and r_fb[0]:
                            latest_report_date = str(r_fb[0])
                            fetched = conn.execute(
                                text("""
                                    SELECT branch_name, side, buy_lots, sell_lots, net_lots,
                                           pct_volume, avg_cost, branch_type, alert_msg
                                    FROM stock_broker_branches
                                    WHERE number = :num AND days_window = :dw AND report_date = :rdt
                                    ORDER BY side ASC, rank_no ASC
                                """),
                                {"num": clean, "dw": norm_days, "rdt": latest_report_date},
                            ).fetchall()
                            for row in fetched:
                                db_rows.append({
                                    "branch_name": row[0],
                                    "side": row[1],
                                    "buy_lots": int(row[2] or 0),
                                    "sell_lots": int(row[3] or 0),
                                    "net_lots": int(row[4] or 0),
                                    "pct_volume": float(row[5] or 0.0),
                                    "avg_cost": float(row[6] or 0.0),
                                    "branch_type": row[7] or "分點",
                                    "alert_msg": row[8],
                                })
                except Exception:
                    pass

        top_buys = sorted([r for r in db_rows if r["net_lots"] > 0], key=lambda x: x["net_lots"], reverse=True)[:5]
        top_sells = sorted([r for r in db_rows if r["net_lots"] < 0], key=lambda x: x["net_lots"])[:5]
        top_sells_sorted = sorted(top_sells, key=lambda x: x["net_lots"], reverse=True)
        combined = top_buys + top_sells_sorted

        if current_price <= 0 and combined:
            current_price = round(float(combined[0].get("avg_cost") or 0.0), 2)

        branches_out = []
        for item in combined:
            cost_val = round(float(item.get("avg_cost") or current_price or 0.0), 2)
            branches_out.append({
                "name": item["branch_name"],
                "buy_lots": int(item.get("buy_lots", 0)),
                "sell_lots": int(item.get("sell_lots", 0)),
                "net_buy": int(item["net_lots"]),
                "pct_volume": round(float(item.get("pct_volume", 0.0)), 2),
                "cost": cost_val,
                "type": item.get("branch_type") or "本土分點",
                "alert": item.get("alert_msg"),
            })

        return {
            "ticker": clean,
            "days": norm_days,
            "report_date": latest_report_date,
            "current_price": current_price,
            "branches": branches_out,
        }
