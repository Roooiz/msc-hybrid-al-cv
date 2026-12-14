FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY al_core/ ./al_core/
COPY app_streamlit/ ./app_streamlit/

RUN pip install --upgrade pip \
    && pip install --index-url "${TORCH_INDEX_URL}" "torch>=2.6.0" "torchvision>=0.21.0" \
    && pip install --no-build-isolation -e ".[ui,encoders]"

EXPOSE 8501

CMD ["streamlit", "run", "app_streamlit/app.py", "--server.address=0.0.0.0", "--server.port=8501"]