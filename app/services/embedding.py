"""向量化：配置了 EMBED_URL 就走独立推理服务，否则在本进程内加载模型。"""
from __future__ import annotations

import threading

import httpx

from ..config import settings

# 模型相关依赖按需导入：api 容器走独立推理服务时不该为 torch 付内存
_model = None
_load_lock = threading.Lock()

_client: httpx.Client | None = None
_client_lock = threading.Lock()


def get_embedder():
    """加载本地嵌入模型（仅本进程内推理时使用）。"""
    global _model
    if _model is None:
        with _load_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(settings.EMBEDDING_MODEL, device="cpu")
    return _model


def is_loaded() -> bool:
    if settings.EMBED_URL:
        return True
    return _model is not None


def encode_local(texts: list[str]) -> list[list[float]]:
    """本地编码，供推理服务容器和本机开发调用。"""
    model = get_embedder()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=False,
    )
    return vectors.tolist()


def _http_client() -> httpx.Client:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = httpx.Client(
                    base_url=settings.EMBED_URL,
                    timeout=settings.INFER_TIMEOUT,
                )
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if settings.EMBED_URL:
        response = _http_client().post("/embed", json={"texts": texts})
        response.raise_for_status()
        return response.json()["vectors"]
    return encode_local(texts)


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]
