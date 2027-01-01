import os
import sys
import logging

# 動態添加 mydjango/demo 到 Python path 中，使 stock_Django module 可以正確載入
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", "demo"))
if DEMO_DIR not in sys.path:
    sys.path.insert(0, DEMO_DIR)

# 設定 logger
logger = logging.getLogger("scheduler.executors")

try:
    from stock_Django.stock_cost import StockCostManager
    from stock_Django.stock_investor import StockInvestorManager
    from stock_Django.stock_investor_tpex import TPExInvestorManager
    from stock_Django.stock_investor_us import USStockInvestorManager
except ImportError as e:
    logger.error(f"無法載入 stock_Django 中的管理器: {e}")
    raise e

from .self_healing_scheduler import SelfHealingScheduler
_healing_scheduler = SelfHealingScheduler()


def execute_tw_stock_cost(remarks: str = None):
    """
    台股股價與籌碼面更新任務執行器
    若 remarks 中包含特定的股票代碼（如 2330），則執行單一更新，否則全量更新。
    已整合自癒保護機制。
    """
    def _task():
        manager = StockCostManager()
        ticker = (remarks or "").strip()
        
        if ticker:
            # 如果使用者輸入了多個代號，如 "2330, 2454"，逐一更新
            tickers = [t.strip() for t in ticker.replace("，", ",").split(",") if t.strip()]
            if len(tickers) > 1:
                logger.info(f"開始更新多個台股代號: {tickers}")
                success = True
                for t in tickers:
                    if not manager.update_single_ticker(t):
                        success = False
                if not success:
                    raise Exception(f"部分台股股價更新失敗: {tickers}")
            else:
                logger.info(f"開始更新單一台股: {tickers[0]}")
                if not manager.update_single_ticker(tickers[0]):
                    raise Exception(f"更新單一台股股價失敗: {tickers[0]}")
        else:
            logger.info("開始更新全台股股價 (上市及上櫃)")
            manager.update_all_cost()
            
    _healing_scheduler.execute_with_healing(_task, breaker_key="tw_stock_cost")

def execute_us_stock_cost(remarks: str = None):
    """
    美股股價與籌碼面更新任務執行器
    若 remarks 中包含特定的股票代碼（如 AAPL），則執行單一更新，否則全量更新。
    已整合自癒保護機制。
    """
    def _task():
        manager = StockCostManager()
        ticker = (remarks or "").strip()
        
        if ticker:
            tickers = [t.strip().upper() for t in ticker.replace("，", ",").split(",") if t.strip()]
            if len(tickers) > 1:
                logger.info(f"開始更新多個美股代號: {tickers}")
                success = True
                for t in tickers:
                    if not manager.update_single_ticker(t):
                        success = False
                if not success:
                    raise Exception(f"部分美股股價更新失敗: {tickers}")
            else:
                logger.info(f"開始更新單一美股: {tickers[0]}")
                if not manager.update_single_ticker(tickers[0]):
                    raise Exception(f"更新單一美股股價失敗: {tickers[0]}")
        else:
            logger.info("開始更新全美股股價")
            manager.update_us_cost()
            
    _healing_scheduler.execute_with_healing(_task, breaker_key="us_stock_cost")

def execute_twse_investor(remarks: str = None):
    """
    台股三大法人買賣超與融資融券 (上市) 更新任務執行器
    已整合雙軌寫入、官方融資融券 REST 同步、快取清理與自癒保護機制。
    """
    def _task():
        logger.info("開始更新台股三大法人買賣超與融資融券 (上市)")
        from stock_Django.sync_margin_cli import fetch_twse_margin, save_margin_data_to_db
        from stock_Django.data_freshness import invalidate_chip_caches
        manager = StockInvestorManager()
        manager.update_investor_data()
        margin_rows = fetch_twse_margin()
        if margin_rows:
            save_margin_data_to_db(margin_rows)
        invalidate_chip_caches(None)

    _healing_scheduler.execute_with_healing(_task, breaker_key="twse_investor")

def execute_tpex_investor(remarks: str = None):
    """
    台股三大法人買賣超與融資融券 (上櫃) 更新任務執行器
    已整合快取清理與自癒保護機制。
    """
    def _task():
        logger.info("開始更新台股三大法人買賣超與融資融券 (上櫃)")
        from stock_Django.data_freshness import invalidate_chip_caches
        manager = TPExInvestorManager()
        manager.update_all_tpex_investors()
        invalidate_chip_caches(None)

    _healing_scheduler.execute_with_healing(_task, breaker_key="tpex_investor")

def execute_us_investor(remarks: str = None):
    """
    美股三大法人持股更新任務執行器
    若 remarks 中指定了代號 (如 AAPL,NVDA)，則更新該清單；
    否則自動選取資料庫成交活躍前 20 檔美股進行更新。
    """
    def _task():
        import re
        from sqlalchemy import text
        from stock_Django.data_freshness import invalidate_chip_caches
        manager = USStockInvestorManager()
        ticker_str = (remarks or "").strip()

        if ticker_str and re.match(r'^[a-zA-Z,\s，.-]+$', ticker_str):
            tickers = [t.strip().upper() for t in ticker_str.replace("，", ",").split(",") if t.strip()]
        else:
            tickers = []
            try:
                with manager.sql_op.engine.connect() as conn:
                    rows = conn.execute(
                        text("""
                            SELECT u.symbol
                            FROM stocks_us u
                            LEFT JOIN (
                                SELECT number, SUM(Close * Volume) AS dollar_vol
                                FROM stock_cost_us
                                WHERE Date >= DATE_SUB((SELECT MAX(Date) FROM stock_cost_us), INTERVAL 10 DAY)
                                GROUP BY number
                            ) c ON c.number = u.symbol
                            WHERE u.status = 'active'
                              AND u.asset_type = 'stock'
                            ORDER BY COALESCE(c.dollar_vol, 0) DESC, u.symbol ASC
                            LIMIT 20
                        """)
                    ).fetchall()
                    tickers = [str(r[0]).strip().upper() for r in rows if r and r[0]]
            except Exception as e_q:
                logger.warning(f"查詢活躍美股清單失敗，回退預設清單: {e_q}")
            if not tickers:
                tickers = ['AAPL', 'NVDA', 'TSLA', 'MSFT', 'AMZN', 'GOOGL', 'META', 'AMD', 'TSM', 'AVGO']

        logger.info(f"開始更新美股法人持股 ({len(tickers)} 檔): {tickers}")
        manager.update_investor_db(tickers)
        invalidate_chip_caches(None)

    _healing_scheduler.execute_with_healing(_task, breaker_key="us_investor")


def execute_tw_margin_sync(remarks: str = None):
    """台股全市場（上市＋上櫃）融資融券餘額同步任務執行器"""
    def _task():
        from stock_Django.sync_margin_cli import sync_recent_margin_days
        from stock_Django.data_freshness import invalidate_chip_caches
        days_back = 5
        if remarks and str(remarks).strip().isdigit():
            days_back = max(1, min(int(str(remarks).strip()), 30))
        res = sync_recent_margin_days(days_back=days_back)
        invalidate_chip_caches(None)
        logger.info(f"全市場融資融券同步完成: {res}")

    _healing_scheduler.execute_with_healing(_task, breaker_key="tw_margin_sync")


def execute_tdcc_distribution(remarks: str = None):
    """台股集保戶全市場股權分散表每週同步任務執行器"""
    def _task():
        from stock_Django.stock_distribution_downloader import TDCCDistributionManager
        from stock_Django.data_freshness import invalidate_chip_caches
        ok = TDCCDistributionManager().run()
        if not ok:
            raise RuntimeError("TDCC 集保股權分散表下載或解析失敗")
        invalidate_chip_caches(None)

    _healing_scheduler.execute_with_healing(_task, breaker_key="tdcc_distribution")


def execute_sec_13f_sync(remarks: str = None):
    """美股 10 大機構 SEC 13F 季度持倉同步任務執行器"""
    def _task():
        import time
        import random
        import django
        if not os.environ.get("DJANGO_SETTINGS_MODULE"):
            os.environ.setdefault("DJANGO_SETTINGS_MODULE", "demo.settings")
            django.setup()
        from sec_edgar.services.edgar_institution_service import EdgarInstitutionService
        svc = EdgarInstitutionService()
        target_ciks = list(svc.KNOWN_INSTITUTIONS.keys())
        if remarks and str(remarks).strip().isdigit():
            target_ciks = [str(remarks).strip().zfill(10)]
        for cik in target_ciks:
            svc.sync_institution_13f(cik, quarters_limit=1)
            time.sleep(random.uniform(2.5, 4.5))

    _healing_scheduler.execute_with_healing(_task, breaker_key="sec_13f_sync")


def execute_tw_stock_price_only(remarks: str = None):
    """
    僅更新台灣股價更新任務執行器
    若 remarks 中包含特定的股票代碼（如 2330），則執行單一更新，否則全量更新。
    """
    execute_tw_stock_cost(remarks)

def execute_us_stock_price_only(remarks: str = None):
    """
    僅更新美國股價更新任務執行器
    若 remarks 中包含特定的股票代碼（如 AAPL），則執行單一更新，否則全量更新。
    """
    execute_us_stock_cost(remarks)

TW_ISIN_CATEGORY_MAP = {
    "股票": "stock",
    "特別股": "preferred",
    "創新板": "innovation",
    "ETF": "etf",
    "臺灣存託憑證(TDR)": "tdr",
}


def _sync_tw_isin_market_list(url: str, market_code: str, market_label: str) -> dict:
    """
    共用台股上市／上櫃 ISIN 清單同步引擎：
    1. 使用 http_security.safe_http_get 透過 SSRF 白名單與 TLS 驗證取得官方資料。
    2. 涵蓋普通股、特別股、創新板、ETF 與 TDR 並分類 asset_type，啟用達安全門檻之軟下市標記。
    3. 同步擷取完整 7 欄更新 stock_table_tw（補齊產業別與 CFI Code）。
    """
    import pandas as pd
    from io import StringIO
    from stock_Django.mySQL_OP import OP_Fun
    from stock_Django.http_security import safe_http_get

    op = OP_Fun()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
    }
    res = safe_http_get(url, headers=headers, timeout=(5, 20))
    res.raise_for_status()
    res.encoding = "big5"

    dfs = pd.read_html(StringIO(res.text))
    if not dfs:
        raise Exception(f"無法讀取台灣{market_label}公司 HTML 表格")

    raw_df = dfs[0]
    header_vals = [str(x).strip() for x in raw_df.iloc[0].tolist()]
    body_df = raw_df.iloc[1:].copy()
    body_df.columns = header_vals

    all_stocks = []
    detail_rows = []
    current_type = ""

    for _, row in body_df.iterrows():
        raw_val = str(row.iloc[0]).strip()
        if "\u3000" not in raw_val:
            if raw_val and raw_val.lower() != "nan":
                current_type = "".join(raw_val.split())
            continue

        asset_type = TW_ISIN_CATEGORY_MAP.get(current_type)
        if not asset_type:
            continue

        symbol, name = [part.strip() for part in raw_val.split("\u3000", 1)]
        if not symbol or symbol == "有價證券代號":
            continue

        all_stocks.append({
            "symbol": symbol,
            "name": name[:100],
            "market": market_code,
            "status": "active",
            "asset_type": asset_type,
        })

        isin_code = str(row.iloc[1]).strip() if len(row) > 1 else ""
        listed_date = str(row.iloc[2]).strip() if len(row) > 2 else ""
        mkt_desc = str(row.iloc[3]).strip() if len(row) > 3 else ""
        industry = str(row.iloc[4]).strip() if len(row) > 4 else ""
        cfi_code = str(row.iloc[5]).strip() if len(row) > 5 else ""
        note = str(row.iloc[6]).strip() if len(row) > 6 else ""
        detail_rows.append({
            "有價證卷代號": symbol,
            "有價證卷名稱": name,
            "國際證卷辨識號碼(ISIN Code)": "" if isin_code.lower() == "nan" else isin_code,
            "上市日": "" if listed_date.lower() == "nan" else listed_date,
            "市場別": market_label if mkt_desc.lower() == "nan" or not mkt_desc else mkt_desc,
            "產業別": "" if industry.lower() == "nan" else industry,
            "CFI Code": "" if cfi_code.lower() == "nan" else cfi_code,
            "備註": "" if note.lower() == "nan" else note,
        })

    if not all_stocks:
        raise Exception(f"未找到任何台灣{market_label}公司資料")

    summary = op.upsert_stocks_info(
        pd.DataFrame(all_stocks),
        market="tw",
        mark_missing_inactive=True,
        min_expected_count=500,
        scoped_market_filter=market_code,
    )
    detail_count = op.upsert_stock_table_tw(pd.DataFrame(detail_rows))
    logger.info(
        f"更新台灣{market_label}清單成功：stocks_tw 寫入 {summary['upserted']} 筆"
        f"（軟下市 {summary['inactivated']} 筆），stock_table_tw 更新 {detail_count} 筆"
    )
    return {**summary, "stock_table_tw_updated": detail_count}


def execute_tw_listed_list_update(remarks: str = None):
    """
    台灣上市公司清單更新任務執行器（含 ETF/特別股/創新板/TDR、stock_table_tw 與軟下市標記）
    """
    def _task():
        logger.info("開始更新台灣上市公司清單...")
        return _sync_tw_isin_market_list(
            url="https://isin.twse.com.tw/isin/C_public.jsp?strMode=2",
            market_code="sii",
            market_label="上市",
        )

    return _healing_scheduler.execute_with_healing(_task, breaker_key="tw_listed_list_update")


def execute_tw_otc_list_update(remarks: str = None):
    """
    台灣上櫃公司清單更新任務執行器（含 ETF/特別股、stock_table_tw 與軟下市標記）
    """
    def _task():
        logger.info("開始更新台灣上櫃公司清單...")
        return _sync_tw_isin_market_list(
            url="https://isin.twse.com.tw/isin/C_public.jsp?strMode=4",
            market_code="otc",
            market_label="上櫃",
        )

    return _healing_scheduler.execute_with_healing(_task, breaker_key="tw_otc_list_update")


def execute_us_stock_list_update(remarks: str = None):
    """
    美國上市公司清單更新任務執行器（含 SEC 安全連線、衍生代碼分類、軟下市暨低頻 Metadata 補充）
    """
    def _task():
        logger.info("開始更新美國上市公司清單...")
        from stock_Django.mySQL_OP import OP_Fun
        from stock_Django.scraper_us import get_us_stock_list

        op = OP_Fun()
        us_stocks = get_us_stock_list()
        if us_stocks.empty:
            raise Exception("未找到任何美國上市公司資料")

        summary = op.upsert_stocks_info(
            us_stocks,
            market='us',
            mark_missing_inactive=True,
            min_expected_count=3000,
        )
        logger.info(
            f"更新美國上市公司成功：寫入 {summary['upserted']} 筆，軟下市標記 {summary['inactivated']} 筆"
        )
        try:
            from stock_Django.metadata_enrichment import MetadataEnricher
            meta_res = MetadataEnricher().enrich_us_stocks(limit=30)
            logger.info(f"順帶補充美股 stock_metadata 完成: {meta_res}")
        except Exception as meta_err:
            logger.warning(f"順帶補充美股 metadata 失敗 (不中斷清單任務): {meta_err}")
        return summary

    return _healing_scheduler.execute_with_healing(_task, breaker_key="us_stock_list_update")


def execute_us_metadata_enrichment(remarks: str = None):
    """美股產業與市值元資料 (stock_metadata) 限速增量補充執行器。"""
    def _task():
        from stock_Django.metadata_enrichment import MetadataEnricher
        limit = 60
        if remarks and str(remarks).strip().isdigit():
            limit = max(1, min(int(str(remarks).strip()), 300))
        res = MetadataEnricher().enrich_us_stocks(limit=limit)
        logger.info(f"[Metadata] 美股產業資訊補充結果: {res}")
        return res

    return _healing_scheduler.execute_with_healing(_task, breaker_key="us_metadata_enrichment")

def execute_sync_notebooklm(remarks: str = None):
    """
    自動化確認 NotebookLM 有無新筆記或新內容，並下載同步至 Wiki 知識庫中，接著自動標記關聯與重建索引。
    """
    logger.info("開始檢查 NotebookLM 筆記本更新狀態...")
    import sys
    import json
    import re
    from datetime import datetime
    
    # 加入 notebooklm-mcp-cli 模組路徑
    sys.path.append(os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", "notebooklm-mcp-cli", "src")))
    try:
        from notebooklm_tools.core.auth import load_cached_tokens
        from notebooklm_tools.core.client import NotebookLMClient
        from notebooklm_tools.services.sources import get_source_content
    except ImportError as e:
        logger.error(f"無法載入 NotebookLM CLI 元件: {e}")
        raise e
        
    tokens = load_cached_tokens()
    if not tokens:
        raise Exception("未找到 NotebookLM 認證資訊，請先執行 'nlm login' 進行登入。")
        
    client = NotebookLMClient(
        cookies=tokens.cookies,
        csrf_token=tokens.csrf_token,
        session_id=tokens.session_id,
        build_label=getattr(tokens, "build_label", "")
    )
    
    # 讀取雲端筆記本清單
    try:
        list_res = client.list_notebooks()
        if isinstance(list_res, list):
            notebooks = list_res
        else:
            notebooks = list_res.get("notebooks", [])
    except Exception as e:
        raise Exception(f"獲取 Notebook 列表失敗: {e}")
        
    logger.info(f"成功取得雲端筆記本清單，共 {len(notebooks)} 個筆記本")
    
    # 本地狀態檔案，紀錄上次同步的修改時間與已同步的 sources 對照
    state_file = r"E:\Obsidian_knowledge\antigravity_knowledge\knowledge\references\notebooklm\sync_state.json"
    os.makedirs(os.path.dirname(state_file), exist_ok=True)
    
    state = {}
    if os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                raw_state = json.load(f)
                # 相容舊格式轉換
                if "notebooks" not in raw_state:
                    state = {"notebooks": {}}
                    for nb_id, modified_at in raw_state.items():
                        state["notebooks"][nb_id] = {
                            "modified_at": modified_at,
                            "sources": {}  # 舊 sources 留空，待本次或後續同步補全
                        }
                else:
                    state = raw_state
        except Exception:
            state = {"notebooks": {}}
    else:
        state = {"notebooks": {}}
            
    def get_val(obj, key, default=""):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    # 決定要同步的筆記本
    target_notebooks = []
    filter_keyword = (remarks or "").strip().lower()
    
    notebook_states = state.setdefault("notebooks", {})
    
    for nb in notebooks:
        nb_id = get_val(nb, "id")
        nb_title = get_val(nb, "title")
        nb_modified = get_val(nb, "modified_at")
        
        # 如果 remarks 指定了關鍵字，進行過濾
        if filter_keyword and filter_keyword not in nb_title.lower() and filter_keyword not in nb_id:
            continue
            
        nb_record = notebook_states.get(nb_id, {})
        last_sync_modified = nb_record.get("modified_at", "")
        # 如果最後修改時間不同，則判定有更新
        if nb_modified != last_sync_modified:
            target_notebooks.append(nb)
            
    if not target_notebooks:
        logger.info("所有筆記本皆在最新狀態，無須同步。")
        return "所有筆記本皆在最新狀態，無須同步。"
        
    logger.info(f"偵測到有 {len(target_notebooks)} 個筆記本需要同步更新。")
    
    synced_files = []
    for nb in target_notebooks:
        nb_id = get_val(nb, "id")
        nb_title = get_val(nb, "title")
        logger.info(f"開始同步筆記本: {nb_title} ({nb_id})...")
        
        nb_record = notebook_states.setdefault(nb_id, {
            "modified_at": "",
            "sources": {}
        })
        synced_sources = nb_record.setdefault("sources", {})
        
        try:
            sources = client.get_notebook_sources_with_types(nb_id)
            logger.info(f"筆記本包含 {len(sources)} 個 sources")
            
            for src in sources:
                src_id = get_val(src, "id")
                src_title = get_val(src, "title")
                
                if not src_title or src_title.strip() == "":
                    continue
                    
                # 檔名清理，移除特殊字元
                clean_title = re.sub(r'[\\/*?:"<>|#]', "", src_title).strip()
                clean_title = clean_title.replace(" ", "_")
                dest_filename = f"{clean_title}.md"
                dest_path = os.path.join(r"E:\Obsidian_knowledge\antigravity_knowledge\knowledge\references\notebooklm", dest_filename)
                
                # 方案 B：如果該 source_id 已經存在於同步狀態中，且本地實體檔案確實存在，則直接跳過下載
                if src_id in synced_sources and os.path.exists(dest_path):
                    logger.info(f" - [跳過已存在] source: {src_title}")
                    continue
                    
                logger.info(f" - [下載中] 讀取 source: {src_title}...")
                try:
                    src_content_res = get_source_content(client, src_id)
                    raw_text = src_content_res.get("content", "")
                    
                    if not raw_text.strip():
                        continue
                    
                    # 轉義內文中的 [[ 與 ]]，防止 Obsidian 誤判為 wikilink 產生空檔案
                    raw_text = raw_text.replace("[[", "\\[\\[").replace("]]", "\\]\\]")
                        
                    # 加上 Frontmatter，用雙引號包裹 title 與 source 以免冒號等特殊字元導致 YAML 解析失敗
                    safe_title = src_title.replace('"', '\\"')
                    safe_source = f"NotebookLM ({nb_title})".replace('"', '\\"')
                    frontmatter = f"---\ntitle: \"{safe_title}\"\ntype: references\ndate: {datetime.now().strftime('%Y-%m-%d')}\nsource: \"{safe_source}\"\n---\n\n"
                    
                    with open(dest_path, "w", encoding="utf-8") as f:
                        f.write(frontmatter + raw_text)
                    synced_files.append(dest_path)
                    
                    # 更新 source 同步狀態
                    synced_sources[src_id] = {
                        "title": src_title,
                        "last_synced": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                    
                except Exception as e:
                    logger.error(f"   下載 source '{src_title}' 失敗: {e}")
                    
            # 同步成功，更新本地修改時間狀態
            nb_record["modified_at"] = get_val(nb, "modified_at")
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            logger.error(f"同步筆記本 '{nb_title}' 失敗: {e}")
            
    if synced_files:
        logger.info(f"成功同步了 {len(synced_files)} 個文件。開始自動後處理優化...")
        
        # 1. 執行 README 重命名防同名衝突
        changed_paths = synced_files
        try:
            from app.rename_readme_files import rename_readmes
            renamed_paths = rename_readmes(changed_files=synced_files)
            if renamed_paths:
                # 重新組合變更路徑
                changed_paths = []
                for p in synced_files:
                    for r in renamed_paths:
                        if os.path.dirname(p) == os.path.dirname(r) and os.path.basename(p).lower() == "readme.md":
                            changed_paths.append(r)
                            break
                    else:
                        if os.path.exists(p):
                            changed_paths.append(p)
        except Exception as e:
            logger.error(f"更名後處理失敗: {e}")
            
        # 2. 執行關聯性標籤標記 (僅增量變更檔案)
        try:
            from app.annotate_wiki_relations import annotate_files
            annotate_files(changed_files=changed_paths)
        except Exception as e:
            logger.error(f"關聯性標記失敗: {e}")
            
        # 3. 增量更新 RAG 向量索引庫
        try:
            from llm_wiki.services.gemini_rag import rag_service
            rag_service.incremental_update(changed_files=changed_paths)
            logger.info("RAG 向量索引庫增量更新成功！")
        except Exception as e:
            logger.error(f"RAG 索引增量更新失敗: {e}")
            
        return f"成功同步了 {len(synced_files)} 個文件並增量重建索引。"
        
    return "無須同步。"

def execute_update_macro_data(remarks: str = None):
    """
    宏觀總體經濟數據 (FRED & 台灣央行/主計總處) 更新任務執行器
    remarks 可以為 "us", "tw" 或空 (代表兩者都更新)，依市場隔離獨立斷路器。
    """
    country = (remarks or "").strip().lower()
    breaker_key = f"update_macro_data_{country}" if country in ("us", "tw") else "update_macro_data"

    def _task():
        from django.core.management import call_command
        logger.info(f"開始更新總體經濟數據，國家篩選: {country or '全部'}")
        if country in ["us", "tw"]:
            call_command('update_macro_data', country=country)
        else:
            call_command('update_macro_data')
    return _healing_scheduler.execute_with_healing(_task, breaker_key=breaker_key)


def _get_taipei_today_str() -> str:
    """
    取得台灣標準時間 (Asia/Taipei, UTC+8) 的當天日期字串 (YYYY-MM-DD)。
    防禦容器或 Django UTC 時區設定導致跨日判斷偏差。
    """
    from datetime import datetime, timezone, timedelta
    tz_taipei = timezone(timedelta(hours=8))
    return datetime.now(tz_taipei).strftime("%Y-%m-%d")


def _classify_ticker_market(ticker: str) -> str:
    """
    根據股票代號格式判斷所屬市場 ('tw' 或 'us')。
    """
    t_upper = str(ticker).strip().upper()
    clean = t_upper.replace(".TWO", "").replace(".TW", "")
    if clean.isdigit() or t_upper.endswith(".TW") or t_upper.endswith(".TWO"):
        return "tw"
    return "us"


def _normalize_date_str(raw_val) -> str:
    """
    將各種可能的日期表示 (YYYY-MM-DD, YYYY/MM/DD, ISO 8601) 統一正規化為 YYYY-MM-DD。
    若無法解析則回傳空字串。
    """
    if not raw_val:
        return ""
    s = str(raw_val).strip()
    if not s:
        return ""
    from datetime import datetime
    s_head = s[:10].replace("/", "-")
    try:
        return datetime.strptime(s_head, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y/%m/%d"):
            try:
                return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
    return ""


def _resolve_news_target_tickers(remarks: str = None, market_filter: str = "all") -> list:
    """
    解析新聞定時更新之目標個股清單，回傳 [(ticker, market), ...]。
    1. 若 remarks 指定代號 (如 '2330, AAPL')，先執行 Unicode NFKC 正規化與白名單驗證後解析指定代號。
    2. 若 remarks 為空，自動掃描 NewsExcelManager.data_dir 下所有既有個股 Excel 檔案。
    3. 若目錄為空，回退至預設核心觀察股清單。
    """
    import re
    import unicodedata
    from stock_Django.news_excel import NewsExcelManager

    clean_remarks = unicodedata.normalize("NFKC", (remarks or "")).strip()
    # 清理重試時附加的 Error 前綴
    if "Error:" in clean_remarks and "|" in clean_remarks:
        clean_remarks = clean_remarks.split("|", 1)[-1].strip()
    elif clean_remarks.startswith("Error:"):
        clean_remarks = ""

    raw_tickers = []
    if clean_remarks and re.match(r"^[A-Za-z0-9\.\-_,\s]+$", clean_remarks):
        for part in clean_remarks.split(","):
            t = part.strip().upper()
            if t and not t.startswith("_"):
                raw_tickers.append(t)

    if not raw_tickers:
        try:
            news_mgr = NewsExcelManager()
            if news_mgr.data_dir and news_mgr.data_dir.exists():
                for xlsx_path in sorted(news_mgr.data_dir.glob("*.xlsx")):
                    stem = xlsx_path.stem.strip()
                    if not stem or stem.startswith("_") or stem.lower() == "news_data":
                        continue
                    if not re.match(r"^[A-Za-z0-9_]+$", stem):
                        continue
                    # 還原檔名中的底線後綴 (例如 2330_TW -> 2330.TW)
                    if stem.endswith("_TWO"):
                        ticker_name = stem[:-4] + ".TWO"
                    elif stem.endswith("_TW"):
                        ticker_name = stem[:-3] + ".TW"
                    else:
                        ticker_name = stem.upper()
                    raw_tickers.append(ticker_name)
        except Exception as e:
            logger.warning(f"掃描 news_data 目錄失敗，將使用預設觀察清單: {e}")

    if not raw_tickers:
        raw_tickers = ["2330", "2454", "0050", "AAPL", "NVDA", "MSFT", "GOOG"]

    resolved = []
    seen = set()
    mf = (market_filter or "all").strip().lower()
    for t in raw_tickers:
        mkt = _classify_ticker_market(t)
        if mf in ("tw", "us") and mkt != mf:
            continue
        if t not in seen:
            seen.add(t)
            resolved.append((t, mkt))

    return resolved


def _filter_and_analyze_today_news(
    ticker: str,
    raw_items: list,
    today_str: str,
    news_mgr,
    agent
) -> tuple:
    """
    嚴格篩選發布日期為 today_str (YYYY-MM-DD) 之當日新聞，
    執行分析前冪等預檢 (Idempotency)，僅對尚未分析入庫的當日新聞呼叫 AgentNewsAnalyzer，
    最後寫入對應 Excel。

    Returns:
        (today_matched_count, newly_analyzed_count, written_count)
    """
    import concurrent.futures

    if not raw_items:
        return (0, 0, 0)

    # 1. 嚴格當日日期過濾 (僅保留正規化後發布日期 == today_str)
    today_items = []
    seen_batch = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        item_date = _normalize_date_str(item.get("日期", ""))
        title = str(item.get("標題", "")).strip()
        if item_date == today_str and title:
            item["日期"] = item_date
            dedup_key = (title.lower(), item_date)
            if dedup_key not in seen_batch:
                seen_batch.add(dedup_key)
                today_items.append(item)

    if not today_items:
        return (0, 0, 0)

    # 2. 分析前冪等預檢：讀取該檔股票既有當日新聞，避免重複呼叫 LLM 消耗配額
    existing_keys = set()
    existing_links = set()
    try:
        existing_rows = news_mgr.read_news(ticker, limit=300)
        for row in existing_rows:
            r_date = _normalize_date_str(row.get("日期", ""))
            r_title = str(row.get("標題", "")).strip()
            r_link = str(row.get("連結", "")).strip()
            r_summary = str(row.get("分析摘要", "")).strip()
            # 已存在且具備有效分析摘要者視為已完成
            if r_date == today_str and r_summary and not r_summary.startswith(("分析異常", "AI 分析")):
                if r_title:
                    existing_keys.add((r_title, r_date))
                if r_link:
                    existing_links.add(r_link)
    except Exception as e:
        logger.warning(f"[{ticker}] 讀取既有新聞進行預檢時發生非阻斷異常: {e}")

    items_to_analyze = []
    for item in today_items:
        t_str = str(item.get("標題", "")).strip()
        d_str = str(item.get("日期", "")).strip()[:10]
        l_str = str(item.get("連結", "")).strip()
        if (t_str, d_str) in existing_keys or (l_str and l_str in existing_links):
            continue
        items_to_analyze.append(item)

    if not items_to_analyze:
        logger.info(f"[{ticker}] 當日 ({today_str}) 共 {len(today_items)} 則新聞皆已分析入庫，跳過重複 AI 分析。")
        return (len(today_items), 0, 0)

    # 3. 執行 AI 新聞分析 (Gemini 3.8 Flash -> Ollama -> 規則兜底)
    enhanced_results = []
    for item in items_to_analyze:
        lang_label = item.get("語言", "zh-TW")
        if agent:
            ai_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future = ai_executor.submit(
                    agent.analyze_news,
                    {
                        "title": item.get("標題", ""),
                        "date": item.get("日期", ""),
                        "content": item.get("內容", ""),
                        "link": item.get("連結", ""),
                        "source": item.get("來源", ""),
                        "language": lang_label,
                    },
                    is_recent=True,
                )
                analysis = future.result(timeout=120)
                item["正負分析"] = analysis.get("positive_negative_analysis", "中立")
                item["市場"] = analysis.get("market", item.get("市場", "TW"))
                conf_val = float(analysis.get("confidence", 0.85))
                item["信心度"] = f"{conf_val:.0%}"
                item["影響範疇"] = analysis.get("impact_scope", "短期")
                item["分析摘要"] = analysis.get("reasoning_summary", "分析完成。")
            except concurrent.futures.TimeoutError:
                logger.warning(f"[{ticker}] AI 新聞分析逾時 (120s): {item.get('標題', '')[:30]}")
                item["信心度"] = "N/A"
                item["影響範疇"] = "短期"
                item["分析摘要"] = "AI 分析逾時 (120s)"
            except Exception as e:
                logger.warning(f"[{ticker}] AI 新聞分析異常: {e}")
                item["信心度"] = "N/A"
                item["影響範疇"] = "短期"
                item["分析摘要"] = f"分析異常: {str(e)[:80]}"
            finally:
                ai_executor.shutdown(wait=False)
        else:
            item["信心度"] = "N/A"
            item["影響範疇"] = "短期"
            item["分析摘要"] = "AI 分析未啟用"

        enhanced_results.append(item)

    # 4. 寫入 Excel
    written = news_mgr.write_news(ticker, enhanced_results)
    return (len(today_items), len(enhanced_results), written)


def execute_daily_news_update(remarks: str = None, market_filter: str = "all"):
    """
    定時更新當天日期 (YYYY-MM-DD) 的所有新聞並進行 AI 新聞分析執行器。
    支援透過 remarks 指定單一或多個股票代號，若留空則自動掃描 news_data 追蹤清單與總體市場頭條。
    已整合 SelfHealingScheduler 自癒保護與單一標的異常隔離。
    """
    def _task():
        from stock_Django.news_scraper_cnyes import CnyesScraper
        from stock_Django.news_scraper_en import CnbcCliScraper
        from stock_Django.news_excel import NewsExcelManager
        from stock_Django.agent_news_analyzer import AgentNewsAnalyzer
        from stock_Django.data_freshness import _set_status, _news_status_key

        today_str = _get_taipei_today_str()
        targets = _resolve_news_target_tickers(remarks=remarks, market_filter=market_filter)
        logger.info(
            f"[DailyNews] 開始執行當日 ({today_str}) 新聞定時更新與 AI 分析 | "
            f"市場篩選: {market_filter} | 目標個股數: {len(targets)}"
        )

        cnyes_scraper = CnyesScraper()
        cnbc_scraper = CnbcCliScraper()
        news_mgr = NewsExcelManager()
        try:
            agent = AgentNewsAnalyzer()
        except Exception as e:
            logger.error(f"[DailyNews] 初始化 AgentNewsAnalyzer 失敗，將降級處理: {e}")
            agent = None

        total_matched = 0
        total_analyzed = 0
        total_written = 0
        failed_tickers = []

        for idx, (ticker, mkt) in enumerate(targets, start=1):
            news_key = _news_status_key(ticker)
            _set_status(news_key, "running", 20, f"[排程] 正在抓取 {ticker} 當日 ({today_str}) 新聞...")
            try:
                raw_results = []
                if mkt == "tw":
                    zh_items = cnyes_scraper.fetch_news(ticker, market="tw", limit=30)
                    for it in zh_items:
                        it["語言"] = "zh-TW"
                    raw_results.extend(zh_items)
                else:
                    zh_items = cnyes_scraper.fetch_news(ticker, market="us", limit=20)
                    for it in zh_items:
                        it["語言"] = "zh-TW"
                    raw_results.extend(zh_items)

                    en_items = cnbc_scraper.fetch_news(ticker, limit=25)
                    for it in en_items:
                        it["語言"] = "en"
                    raw_results.extend(en_items)

                matched, analyzed, written = _filter_and_analyze_today_news(
                    ticker=ticker,
                    raw_items=raw_results,
                    today_str=today_str,
                    news_mgr=news_mgr,
                    agent=agent,
                )
                total_matched += matched
                total_analyzed += analyzed
                total_written += written

                _set_status(
                    news_key,
                    "done",
                    100,
                    f"完成 {ticker} 當日 ({today_str}) 新聞更新：符合當日 {matched} 則，新分析 {analyzed} 則，寫入 {written} 則",
                )
                logger.info(
                    f"[DailyNews] ({idx}/{len(targets)}) {ticker} [{mkt.upper()}] 完成 | "
                    f"當日新聞: {matched} 則 | 新 AI 分析: {analyzed} 則 | 新增寫入: {written} 則"
                )
            except Exception as ticker_err:
                failed_tickers.append(ticker)
                logger.error(f"[DailyNews] 個股 {ticker} 新聞更新發生異常 (已隔離): {ticker_err}")
                _set_status(news_key, "error", 0, f"排程更新異常: {str(ticker_err)[:80]}")

        # 若未指定特定個股，同步抓取當日市場總體頭條寫入 _general.xlsx
        clean_rem = (remarks or "").strip()
        if not clean_rem or clean_rem.startswith("Error:"):
            try:
                general_raw = []
                mf = (market_filter or "all").strip().lower()
                if mf in ("all", "tw"):
                    tw_gen = cnyes_scraper.search_news("台股", limit=25)
                    for it in tw_gen:
                        it["語言"] = "zh-TW"
                    general_raw.extend(tw_gen)
                if mf in ("all", "us"):
                    us_gen = cnbc_scraper.fetch_news("US Market", limit=20)
                    for it in us_gen:
                        it["語言"] = "en"
                    general_raw.extend(us_gen)

                if general_raw:
                    g_matched, g_analyzed, g_written = _filter_and_analyze_today_news(
                        ticker="_general",
                        raw_items=general_raw,
                        today_str=today_str,
                        news_mgr=news_mgr,
                        agent=agent,
                    )
                    total_matched += g_matched
                    total_analyzed += g_analyzed
                    total_written += g_written
                    logger.info(
                        f"[DailyNews] 總體市場頭條 (_general) 完成 | "
                        f"當日新聞: {g_matched} 則 | 新 AI 分析: {g_analyzed} 則 | 新增寫入: {g_written} 則"
                    )
            except Exception as gen_err:
                logger.warning(f"[DailyNews] 總體市場頭條 (_general) 更新異常 (非阻斷): {gen_err}")

        if targets and len(failed_tickers) == len(targets):
            raise RuntimeError(f"所有目標個股新聞更新均失敗: {failed_tickers}")

        summary_msg = (
            f"當日 ({today_str}) 新聞定時更新與 AI 分析完成：共掃描 {len(targets)} 檔標的，"
            f"符合當日新聞 {total_matched} 則，執行 AI 分析 {total_analyzed} 則，新增寫入 {total_written} 則。"
        )
        logger.info(f"[DailyNews] {summary_msg}")
        return summary_msg

    return _healing_scheduler.execute_with_healing(_task, breaker_key=f"daily_news_update_{market_filter}")


def _ensure_django_ready() -> None:
    """確保 Django ORM 與 AppRegistry 已初始化，供 sec_edgar 等模組調用。"""
    import django
    from django.apps import apps
    if not os.environ.get("DJANGO_SETTINGS_MODULE"):
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "demo.settings")
    if not apps.ready:
        django.setup()


def _parse_fundamental_tickers(remarks: str = None) -> list:
    """
    嚴格驗證並解析 remarks 中的股票代號清單，過濾失敗重試殘留之錯誤字串。
    回傳正規化後的代號清單（空清單代表改採全市場/追蹤清單更新）。
    """
    import re

    raw = (remarks or "").strip()
    if not raw:
        return []

    if "Error:" in raw or "Heartbeat timeout:" in raw or "系統重啟" in raw:
        if " | " in raw:
            raw = raw.split(" | ", 1)[-1].strip()
        else:
            return []

    ticker_pattern = re.compile(r'^(?:\d{4,6}[A-Za-z]?(?:\.TW|\.TWO)?|[A-Za-z]{1,6}(?:[.-][A-Za-z]{1,3})?)$')
    parsed = []
    for token in raw.replace("，", ",").split(","):
        cleaned = token.strip().upper()
        if cleaned and ticker_pattern.match(cleaned):
            parsed.append(cleaned)
        elif cleaned:
            logger.warning(f"[Fundamental] 忽略不合法之代號參數: {cleaned[:40]}")
    return list(dict.fromkeys(parsed))


def _is_tw_fundamental_ticker(ticker: str) -> bool:
    """依據代號格式判斷是否為台股標的（支援純數字、.TW、.TWO）。"""
    upper = str(ticker or "").strip().upper()
    if upper.endswith(".TW") or upper.endswith(".TWO"):
        return True
    base = upper.rstrip("LBR") if len(upper) >= 5 and upper[:4].isdigit() else upper
    return base.isdigit()


def _select_stale_fundamental_symbols(engine, market: str, limit: int = 15) -> list:
    """
    自本機資料庫挑選出缺失或較久未更新季報的活躍追蹤個股清單（依缺失/舊季優先排序）。
    採用索引 EXISTS / 批次檢核，避免對 2,000 萬筆等級財報表進行全表 GROUP BY 掃描。
    """
    from sqlalchemy import bindparam, text

    market_norm = (market or "tw").strip().lower()
    safe_limit = max(1, min(int(limit), 50))
    symbols = []

    try:
        with engine.connect() as conn:
            if market_norm == "tw":
                # 優先挑選尚無任何財報紀錄之活躍台股（走 idx_unique_item 索引 Not exists，毫秒級回傳）
                rows = conn.execute(
                    text("""
                        SELECT s.symbol
                        FROM stocks_tw s
                        WHERE s.status = 'active'
                          AND s.asset_type IN ('stock', 'innovation')
                          AND s.symbol REGEXP '^[1-9][0-9]{3}$'
                          AND NOT EXISTS (
                              SELECT 1 FROM financial_raw_tw r WHERE r.symbol = s.symbol
                          )
                        ORDER BY s.symbol ASC
                        LIMIT :lim
                    """),
                    {"lim": safe_limit},
                ).fetchall()
                symbols = [str(r[0]).strip() for r in rows if r and r[0]]

                if len(symbols) < safe_limit:
                    cand_rows = conn.execute(
                        text("""
                            SELECT s.symbol
                            FROM stocks_tw s
                            LEFT JOIN stock_metrics m ON m.symbol = s.symbol AND m.market = 'tw'
                            WHERE s.status = 'active'
                              AND s.asset_type IN ('stock', 'innovation')
                              AND s.symbol REGEXP '^[1-9][0-9]{3}$'
                            ORDER BY COALESCE(m.updated_at, '1970-01-01') ASC, s.symbol ASC
                            LIMIT :cand_lim
                        """),
                        {"cand_lim": safe_limit * 5},
                    ).fetchall()
                    candidates = [str(r[0]).strip() for r in cand_rows if r and r[0] and str(r[0]).strip() not in symbols]
                    if candidates:
                        q_stmt = text("""
                            SELECT symbol, MAX(year * 10 + quarter) AS latest_q
                            FROM financial_raw_tw
                            WHERE symbol IN :syms
                            GROUP BY symbol
                        """).bindparams(bindparam("syms", expanding=True))
                        q_map = {str(r[0]).strip(): int(r[1] or 0) for r in conn.execute(q_stmt, {"syms": candidates}).fetchall()}
                        candidates.sort(key=lambda sym: (q_map.get(sym, 0), sym))
                        symbols.extend(candidates[: safe_limit - len(symbols)])
            else:
                # 美股優先 1：同時缺少 XBRL 與 Raw 季報之活躍股票
                rows_both = conn.execute(
                    text("""
                        SELECT s.symbol
                        FROM stocks_us s
                        WHERE s.status = 'active'
                          AND s.asset_type = 'stock'
                          AND s.symbol REGEXP '^[A-Z]{1,5}([.-][A-Z]{1,2})?$'
                          AND NOT EXISTS (
                              SELECT 1 FROM sec_financial_xbrl x WHERE x.ticker = s.symbol
                          )
                          AND NOT EXISTS (
                              SELECT 1 FROM financial_raw_us r WHERE r.symbol = s.symbol
                          )
                        ORDER BY s.symbol ASC
                        LIMIT :lim
                    """),
                    {"lim": safe_limit},
                ).fetchall()
                symbols = [str(r[0]).strip().upper() for r in rows_both if r and r[0]]

                # 美股優先 2：尚無 sec_financial_xbrl 之活躍股票
                if len(symbols) < safe_limit:
                    rem = safe_limit - len(symbols)
                    rows_xbrl = conn.execute(
                        text("""
                            SELECT s.symbol
                            FROM stocks_us s
                            WHERE s.status = 'active'
                              AND s.asset_type = 'stock'
                              AND s.symbol REGEXP '^[A-Z]{1,5}([.-][A-Z]{1,2})?$'
                              AND NOT EXISTS (
                                  SELECT 1 FROM sec_financial_xbrl x WHERE x.ticker = s.symbol
                              )
                            ORDER BY s.symbol ASC
                            LIMIT :lim
                        """),
                        {"lim": rem + len(symbols)},
                    ).fetchall()
                    for r in rows_xbrl:
                        sym = str(r[0]).strip().upper() if r and r[0] else ""
                        if sym and sym not in symbols:
                            symbols.append(sym)
                            if len(symbols) >= safe_limit:
                                break

                # 美股優先 3：依指標更新時間取有限候選窗口再查季報新舊，避免 2,000 萬筆全表掃描
                if len(symbols) < safe_limit:
                    cand_rows = conn.execute(
                        text("""
                            SELECT s.symbol
                            FROM stocks_us s
                            LEFT JOIN stock_metrics m ON m.symbol = s.symbol AND m.market = 'us'
                            WHERE s.status = 'active'
                              AND s.asset_type = 'stock'
                              AND s.symbol REGEXP '^[A-Z]{1,5}([.-][A-Z]{1,2})?$'
                            ORDER BY COALESCE(m.updated_at, '1970-01-01') ASC, s.symbol ASC
                            LIMIT :cand_lim
                        """),
                        {"cand_lim": safe_limit * 5},
                    ).fetchall()
                    candidates = [str(r[0]).strip().upper() for r in cand_rows if r and r[0] and str(r[0]).strip().upper() not in symbols]
                    if candidates:
                        q_stmt = text("""
                            SELECT symbol, MAX(year * 10 + quarter) AS latest_q
                            FROM financial_raw_us
                            WHERE symbol IN :syms
                            GROUP BY symbol
                        """).bindparams(bindparam("syms", expanding=True))
                        q_map = {str(r[0]).strip().upper(): int(r[1] or 0) for r in conn.execute(q_stmt, {"syms": candidates}).fetchall()}
                        candidates.sort(key=lambda sym: (q_map.get(sym, 0), sym))
                        symbols.extend(candidates[: safe_limit - len(symbols)])
    except Exception as exc:
        logger.warning(f"[Fundamental] 查詢 {market_norm.upper()} 待更新清單失敗，啟用保底清單: {exc}")

    if not symbols:
        return ["2330", "2317", "2454", "2382", "2308"] if market_norm == "tw" else ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"]
    return symbols


def _update_single_tw_fundamental(symbol: str, sql_op, sync_metric: bool = True) -> dict:
    """更新單一台股基本面：stock_metrics (PE/PB/殖利率) 與 financial_raw_tw (MOPS 季報)。"""
    from stock_Django.data_freshness import sync_single_tw_metric, invalidate_chip_caches
    from valuation.services.financial_data import FinancialDataLoader

    metric_res = {"synced": 0}
    if sync_metric:
        metric_res = sync_single_tw_metric(sql_op.engine, symbol)

    loader = FinancialDataLoader(symbol)
    loader.ensure_data_freshness_sync()
    invalidate_chip_caches(symbol)
    return {"symbol": symbol, "metric_synced": metric_res.get("synced", 0)}


def _update_single_us_fundamental(symbol: str, sql_op, edgar_svc=None, sync_metric: bool = True) -> dict:
    """
    更新單一美股基本面：
    1. stock_metrics (PE/PB/殖利率 via yfinance)
    2. financial_raw_us (SEC EDGAR CompanyFacts via FinancialDataLoader)
    3. SecFinancialXbrl (sec_edgar 模組 EdgarFinancialService)
    """
    from stock_Django.data_freshness import sync_single_us_metric, invalidate_chip_caches
    from valuation.services.financial_data import FinancialDataLoader

    clean_sym = str(symbol or "").strip().upper()
    loader = FinancialDataLoader(clean_sym)
    loader.ensure_data_freshness_sync()

    xbrl_count = 0
    if edgar_svc is not None:
        try:
            xbrl_res = edgar_svc.sync_financials_by_ticker(clean_sym)
            xbrl_count = int(xbrl_res.get("count", 0) or 0)
            logger.info(f"[Fundamental] {clean_sym} sec_edgar XBRL 同步結果: {xbrl_res.get('status')} ({xbrl_count} 筆)")
        except Exception as xbrl_err:
            logger.warning(f"[Fundamental] {clean_sym} sec_edgar XBRL 同步失敗 (不中斷主流程): {xbrl_err}")

    metric_res = {"synced": 0}
    if sync_metric:
        metric_res = sync_single_us_metric(sql_op.engine, clean_sym)

    invalidate_chip_caches(clean_sym)
    return {"symbol": clean_sym, "metric_synced": metric_res.get("synced", 0), "xbrl_count": xbrl_count}


def _run_tw_fundamental_batch(tickers: list = None) -> dict:
    """執行台股基本面更新批次（含單股異常隔離與 MOPS 隨機延遲）。"""
    import random
    import time
    from stock_Django.mySQL_OP import OP_Fun
    from stock_Django.data_freshness import sync_market_metrics_task, sync_tw_monthly_revenue_task

    sql_op = OP_Fun()
    is_batch_all = not bool(tickers)
    metrics_synced = 0
    monthly_rev_summary = {}

    if is_batch_all:
        metrics_summary = sync_market_metrics_task(sql_op.engine, market="tw")
        metrics_synced = int(metrics_summary.get("tw_synced", 0) or 0)
        try:
            monthly_rev_summary = sync_tw_monthly_revenue_task(sql_op.engine, force=True)
        except Exception as rev_exc:
            logger.warning(f"台股月營收排程同步失敗 (不中斷個股財報批次): {rev_exc}")
        targets = _select_stale_fundamental_symbols(sql_op.engine, market="tw", limit=10)
    else:
        try:
            monthly_rev_summary = sync_tw_monthly_revenue_task(sql_op.engine, force=False)
        except Exception as rev_exc:
            logger.warning(f"台股月營收增量同步失敗: {rev_exc}")
        targets = tickers

    succeeded = []
    failed = []
    for idx, sym in enumerate(targets):
        try:
            item_res = _update_single_tw_fundamental(sym, sql_op, sync_metric=not is_batch_all)
            metrics_synced += int(item_res.get("metric_synced", 0) or 0)
            succeeded.append(sym)
            logger.info(f"[Fundamental-TW] ({idx + 1}/{len(targets)}) {sym} 更新完成")
        except Exception as exc:
            failed.append({"symbol": sym, "error": str(exc)})
            logger.error(f"[Fundamental-TW] ({idx + 1}/{len(targets)}) {sym} 更新失敗 (已隔離): {exc}")
        if idx < len(targets) - 1:
            time.sleep(random.uniform(1.5, 3.0))

    if targets and len(failed) == len(targets) and metrics_synced == 0:
        raise RuntimeError(f"台股基本面更新全數失敗: {failed[:3]}")

    return {
        "market": "tw",
        "metrics_synced": metrics_synced,
        "targets": len(targets),
        "succeeded": len(succeeded),
        "failed": len(failed),
    }


def _run_us_fundamental_batch(tickers: list = None) -> dict:
    """執行美股基本面更新批次（含 yfinance/SEC 限流保護與 sec_edgar XBRL 連動）。"""
    import random
    import time
    from stock_Django.mySQL_OP import OP_Fun
    from stock_Django.data_freshness import sync_market_metrics_task

    _ensure_django_ready()
    from sec_edgar.services.edgar_financial_service import EdgarFinancialService

    sql_op = OP_Fun()
    edgar_svc = EdgarFinancialService()
    is_batch_all = not bool(tickers)
    metrics_synced = 0

    if is_batch_all:
        metrics_summary = sync_market_metrics_task(sql_op.engine, market="us")
        metrics_synced = int(metrics_summary.get("us_synced", 0) or 0)
        targets = _select_stale_fundamental_symbols(sql_op.engine, market="us", limit=15)
    else:
        targets = tickers

    succeeded = []
    failed = []
    for idx, sym in enumerate(targets):
        try:
            item_res = _update_single_us_fundamental(sym, sql_op, edgar_svc=edgar_svc, sync_metric=not is_batch_all)
            metrics_synced += int(item_res.get("metric_synced", 0) or 0)
            succeeded.append(sym)
            logger.info(f"[Fundamental-US] ({idx + 1}/{len(targets)}) {sym} 更新完成")
        except Exception as exc:
            failed.append({"symbol": sym, "error": str(exc)})
            logger.error(f"[Fundamental-US] ({idx + 1}/{len(targets)}) {sym} 更新失敗 (已隔離): {exc}")
        if idx < len(targets) - 1:
            time.sleep(random.uniform(0.8, 1.8))

    if targets and len(failed) == len(targets) and metrics_synced == 0:
        raise RuntimeError(f"美股基本面更新全數失敗: {failed[:3]}")

    return {
        "market": "us",
        "metrics_synced": metrics_synced,
        "targets": len(targets),
        "succeeded": len(succeeded),
        "failed": len(failed),
    }


def execute_tw_fundamental_update(remarks: str = None):
    """台股基本面更新執行器（stock_metrics + financial_raw_tw）。"""
    def _task():
        tickers = _parse_fundamental_tickers(remarks)
        tw_tickers = [t for t in tickers if _is_tw_fundamental_ticker(t)] if tickers else []
        if tickers and not tw_tickers:
            raise ValueError(f"找不到有效台股代號: {tickers}")
        res = _run_tw_fundamental_batch(tw_tickers or None)
        logger.info(f"[Fundamental-TW] 任務完成: {res}")
        return res

    return _healing_scheduler.execute_with_healing(_task, breaker_key="tw_fundamental_update")


def execute_us_fundamental_update(remarks: str = None):
    """美股基本面更新執行器（stock_metrics + financial_raw_us + sec_edgar SecFinancialXbrl）。"""
    def _task():
        tickers = _parse_fundamental_tickers(remarks)
        us_tickers = [t for t in tickers if not _is_tw_fundamental_ticker(t)] if tickers else []
        if tickers and not us_tickers:
            raise ValueError(f"找不到有效美股代號: {tickers}")
        res = _run_us_fundamental_batch(us_tickers or None)
        logger.info(f"[Fundamental-US] 任務完成: {res}")
        return res

    return _healing_scheduler.execute_with_healing(_task, breaker_key="us_fundamental_update")


def execute_fundamental_update(remarks: str = None):
    """台美股雙市場基本面更新執行器，依 remarks 自動分流市場或執行全市場更新。"""
    def _task():
        tickers = _parse_fundamental_tickers(remarks)
        results = {}
        if tickers:
            tw_tickers = [t for t in tickers if _is_tw_fundamental_ticker(t)]
            us_tickers = [t for t in tickers if not _is_tw_fundamental_ticker(t)]
            if tw_tickers:
                results["tw"] = _run_tw_fundamental_batch(tw_tickers)
            if us_tickers:
                results["us"] = _run_us_fundamental_batch(us_tickers)
        else:
            errors = []
            try:
                results["tw"] = _run_tw_fundamental_batch(None)
            except Exception as tw_err:
                errors.append(f"TW: {tw_err}")
                logger.error(f"[Fundamental] 台股批次更新失敗 (不阻斷美股): {tw_err}")
            try:
                results["us"] = _run_us_fundamental_batch(None)
            except Exception as us_err:
                errors.append(f"US: {us_err}")
                logger.error(f"[Fundamental] 美股批次更新失敗: {us_err}")
            if len(errors) == 2:
                raise RuntimeError(" | ".join(errors))
        logger.info(f"[Fundamental] 綜合基本面任務完成: {results}")
        return results

    return _healing_scheduler.execute_with_healing(_task, breaker_key="fundamental_update")


# 任務執行器對照表
EXECUTORS = {
    "tw_stock_cost": execute_tw_stock_cost,
    "us_stock_cost": execute_us_stock_cost,
    "tw_stock_price_only": execute_tw_stock_price_only,
    "us_stock_price_only": execute_us_stock_price_only,
    "fundamental_update": execute_fundamental_update,
    "tw_fundamental_update": execute_tw_fundamental_update,
    "us_fundamental_update": execute_us_fundamental_update,
    "twse_investor": execute_twse_investor,
    "tpex_investor": execute_tpex_investor,
    "us_investor": execute_us_investor,
    "tw_margin_sync": execute_tw_margin_sync,
    "tdcc_distribution": execute_tdcc_distribution,
    "sec_13f_sync": execute_sec_13f_sync,
    "tw_listed_list_update": execute_tw_listed_list_update,
    "tw_otc_list_update": execute_tw_otc_list_update,
    "us_stock_list_update": execute_us_stock_list_update,
    "us_metadata_enrichment": execute_us_metadata_enrichment,
    "sync_notebooklm": execute_sync_notebooklm,
    "update_macro_data": execute_update_macro_data,
    "update_macro_data_us": lambda remarks=None: execute_update_macro_data(remarks="us"),
    "update_macro_data_tw": lambda remarks=None: execute_update_macro_data(remarks="tw"),
    "daily_news_update": lambda remarks=None: execute_daily_news_update(remarks=remarks, market_filter="all"),
    "tw_news_daily": lambda remarks=None: execute_daily_news_update(remarks=remarks, market_filter="tw"),
    "us_news_daily": lambda remarks=None: execute_daily_news_update(remarks=remarks, market_filter="us"),
}
