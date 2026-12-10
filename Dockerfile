# Step 22: two application entrypoints from one dependency layer.
# Build context: equipops-ai project root. Never COPY local .env or data/.
FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp
WORKDIR /app
RUN groupadd --system equipops && useradd --system --gid equipops --home-dir /home/equipops --create-home equipops
COPY requirements.txt ./
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt
COPY --chown=equipops:equipops src/ ./src/
RUN mkdir -p /app/data && chown equipops:equipops /app/data
USER equipops

FROM runtime AS api
EXPOSE 8000
# Bind to container network: compose publishes this ONLY on 127.0.0.1 host.
# Importing the app factory preserves Step 20 auth and Step 21 metrics.
CMD ["python", "-m", "uvicorn", "equipops_monitoring:create_monitored_app", "--factory", "--app-dir", "/app/src", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM runtime AS dashboard
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "src/equipops_dashboard.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true", "--server.enableCORS", "true", "--server.enableXsrfProtection", "true", "--browser.gatherUsageStats", "false"]
