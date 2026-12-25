# =================================================================
# STAGE 1: BUILDER - 建置虛擬環境與安裝 Python Wheels
# =================================================================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

# 安裝編譯所需之系統工具鏈與 C 函式庫標頭檔 (mysqlclient 等 sdist 依賴所需)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    make \
    curl \
    default-libmysqlclient-dev \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# 建立獨立虛擬環境 /opt/venv 並安裝專案分層依賴
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip setuptools wheel

# 複製分層 requirements
COPY requirements/ /build/requirements/
COPY requirements.txt /build/

# 分層安裝依賴以最大化 Docker Layer Cache 並確保全域相容性
# 步驟 1：先安裝 NumPy 2.x 與 PyTorch 2.9.1 CPU 版本 (避免與 TensorFlow CUDA 套件發生符號衝突)
RUN pip install --no-cache-dir "numpy>=2.2.0,<2.5.0" && \
    pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu

# 步驟 2：於單一聯合解析階段安裝所有分層依賴並執行 pip check，避免後層靜默覆寫
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r /build/requirements/base.txt \
    -r /build/requirements/ml.txt \
    -r /build/requirements/scraping.txt \
    -r /build/requirements/production.txt && \
    pip check

# =================================================================
# STAGE 2: RUNTIME - 輕量化安全執行環境 (Non-Root)
# =================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# 安裝最小運行時依賴：MySQL Client 函式庫、OpenCV 執行庫 (libgl1, libglib)、Headless Chromium 與網路除錯工具
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-mysql-client \
    libgl1 \
    libglib2.0-0 \
    chromium \
    chromium-driver \
    curl \
    netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

# 自 Builder 複製完整虛擬環境
COPY --from=builder /opt/venv /opt/venv

# 建置期關鍵數值與機器學習套件匯入冒煙驗證 (NumPy 2.x + PyArrow + TA-Lib + TF + Torch CPU + httpx)
RUN /opt/venv/bin/python -c "\
import importlib.metadata as m, httpx, django, celery, google.genai, numpy, pandas, scipy, sklearn, talib, pyarrow, edgar, tensorflow, torch, cv2, spacy, shap, faiss, yfinance, lxml, MySQLdb; \
assert int(numpy.__version__.split('.')[0]) == 2, f'Expected NumPy 2.x, got {numpy.__version__}'; \
assert int(pandas.__version__.split('.')[0]) == 2, f'Expected Pandas 2.x, got {pandas.__version__}'; \
assert '+cpu' in torch.__version__, f'Expected PyTorch CPU wheel, got {torch.__version__}'; \
print('Smoke check OK:', {'numpy': numpy.__version__, 'pandas': pandas.__version__, 'pyarrow': pyarrow.__version__, 'edgartools': m.version('edgartools'), 'talib': m.version('TA-Lib'), 'tf': tensorflow.__version__, 'torch': torch.__version__, 'httpx': httpx.__version__})"

# 安裝 Playwright 無頭瀏覽器至共用路徑，確保非特權使用者 djangouser 可讀取與執行
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers
RUN mkdir -p /opt/pw-browsers && \
    /opt/venv/bin/playwright install --with-deps chromium && \
    chmod -R a+rX /opt/pw-browsers && \
    rm -rf /var/lib/apt/lists/*

# 建立非特權使用者 djangouser (UID 1000) 防禦容器破殼提權攻擊
RUN groupadd -r djangouser && useradd -r -u 1000 -g djangouser -m -d /home/djangouser djangouser

# 建立應用程式主目錄與持久化目錄並分配權限
WORKDIR /app
RUN mkdir -p /app/staticfiles /app/media && \
    chown -R djangouser:djangouser /app

# 複製專案代碼與入口腳本
COPY --chown=djangouser:djangouser . /app/
RUN chmod +x /app/entrypoint.sh

# 切換為非特權使用者運行進程
USER djangouser

EXPOSE 8000

# 入口腳本與預設 ASGI 啟動指令 (Gunicorn + UvicornWorker)
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["gunicorn", "demo.asgi:application", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000", "--workers", "4", "--timeout", "120", "--graceful-timeout", "120", "--max-requests", "1000", "--max-requests-jitter", "50", "--access-logfile", "-", "--error-logfile", "-"]
