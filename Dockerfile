# Образ службы памяти: Python, SQLite и HTTP-клиент, ничего больше.
# Модели и CUDA здесь не нужны — векторы считает отдельная служба
# onesmcp-embeddings, память зовёт её по сети.
FROM python:3.12-slim

# uv ставится с PyPI, а не из ghcr-образа: в ghcr.io/astral-sh/uv нужного тега
# может не быть, а PyPI отдаёт колесо под любую архитектуру из lock-файла.
RUN pip install --no-cache-dir uv==0.13.9

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/onesmcp \
    ONESMCP_MEMORY_HOST=0.0.0.0 \
    ONESMCP_MEMORY_PORT=49510 \
    ONESMCP_MEMORY_DB_PATH=/data/memory.db \
    ONESMCP_MEMORY_EMBEDDINGS_URL=http://onesmcp-embeddings:60174

WORKDIR /src

# Зависимости — отдельным слоем по запертому uv.lock: правка кода его не
# инвалидирует. --no-install-project: сам пакет ставится следующим слоем.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project \
 && uv cache clean

# Пакет собирается из исходников этого же коммита, а не из индекса PyPI.
COPY . /src
RUN uv pip install --python /opt/onesmcp/bin/python --no-deps . \
 && uv cache clean

ENV PATH="/opt/onesmcp/bin:$PATH"

# Служба не работает под root: базе нужен только /data. Владелец каталога
# задан в образе, поэтому именованный том получает те же права при создании.
RUN useradd --system --uid 10001 --home-dir /nonexistent --shell /usr/sbin/nologin memory \
 && mkdir -p /data \
 && chown 10001:10001 /data
USER 10001

VOLUME ["/data"]
EXPOSE 49510

# Готовность, а не живость: /health отвечает и тогда, когда вычислитель
# недоступен, — это отдельное состояние, о котором сообщает поиск.
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import json,os,sys,urllib.request as u; d=json.load(u.urlopen('http://127.0.0.1:'+os.environ.get('ONESMCP_MEMORY_PORT','49510')+'/health',timeout=2)); sys.exit(0 if d.get('status')=='ok' else 1)"]

CMD ["onesmcp-memory"]
