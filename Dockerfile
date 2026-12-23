# 单容器镜像：FastAPI + 嵌入式 Chroma，模型与数据通过挂载提供。
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# CPU 版 PyTorch 依赖 libgomp
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./

# torch 已在 pyproject 中固定到 CPU 源，不会拉取 CUDA 运行时。
# kubernetes / onnxruntime 是 chromadb 的传递依赖，本服务用不到，跳过安装省约 200MB。
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project \
        --no-install-package kubernetes \
        --no-install-package onnxruntime

COPY app ./app

EXPOSE 8000

CMD ["/app/.venv/bin/python", "-m", "uvicorn", "app.main:app", \
     "--host", "0.0.0.0", "--port", "8000"]
