FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libgl1 \
    libglib2.0-0

WORKDIR /app

COPY pyproject.toml requirements.txt ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --index-url "${TORCH_INDEX_URL}" "torch>=2.6.0" "torchvision>=0.21.0" \
    && uv pip install --system --no-build-isolation -r requirements.txt \
    && uv pip install --system --no-build-isolation ".[ui,encoders]"

COPY al_core/ ./al_core/
COPY app_streamlit/ ./app_streamlit/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --no-build-isolation --no-deps -e ".[ui,encoders]"

EXPOSE 8501

CMD ["streamlit", "run", "app_streamlit/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
