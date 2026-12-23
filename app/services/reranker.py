"""重排：配置了 RERANK_URL 就走独立推理服务，否则在本进程内加载模型。"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import httpx

from ..config import settings

# 模型相关依赖按需导入：api 容器走独立推理服务时不该为 torch 付内存
_reranker = None
_load_failed = False
_load_lock = threading.Lock()

_client: httpx.Client | None = None
_client_lock = threading.Lock()

# 同一 query + 同一片段在多轮追问里会反复出现，缓存打分省掉大部分计算
_score_cache: OrderedDict[str, float] = OrderedDict()
_cache_lock = threading.Lock()


def get_reranker():
    """懒加载本地重排模型。加载失败返回 None，不抛异常，避免影响主流程。"""
    global _reranker, _load_failed
    if _reranker is not None:
        return _reranker
    if _load_failed:
        return None
    with _load_lock:
        if _reranker is not None:
            return _reranker
        if _load_failed:
            return None
        try:
            import torch
            from FlagEmbedding import FlagReranker

            _reranker = FlagReranker(
                model_name_or_path=settings.RERANKER_MODEL,
                use_fp16=torch.cuda.is_available(),   # CPU 上必须 False
                query_max_length=128,                 # 给 passage 留出窗口
                max_length=settings.RERANK_MAX_TOKENS,  # 与切块长度对齐，越短越快
            )
            return _reranker
        except Exception as e:
            print(f"[warn] 加载 reranker 失败，跳过重排: {e}")
            _load_failed = True
            return None


def status() -> bool | None:
    """None 表示尚未尝试加载。"""
    if settings.RERANK_URL:
        return True
    if _reranker is not None:
        return True
    if _load_failed:
        return False
    return None


def score_local(query: str, passages: list[str]) -> list[float]:
    """本地打分，供推理服务容器和本机开发调用。"""
    model = get_reranker()
    if model is None or not passages:
        return []
    scores = model.compute_score([[query, p] for p in passages], normalize=True)
    if isinstance(scores, (int, float)):
        return [float(scores)]
    return [float(s) for s in scores]


def _http_client() -> httpx.Client:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = httpx.Client(
                    base_url=settings.RERANK_URL,
                    timeout=settings.INFER_TIMEOUT,
                )
    return _client


def _score(query: str, passages: list[str]) -> list[float]:
    if settings.RERANK_URL:
        response = _http_client().post(
            "/rerank",
            json={"query": query, "passages": passages},
        )
        response.raise_for_status()
        return [float(s) for s in response.json()["scores"]]
    return score_local(query, passages)


def _cache_key(query: str, text: str) -> str:
    return hashlib.sha1(f"{query}\x00{text}".encode("utf-8")).hexdigest()


def _cache_get(key: str) -> float | None:
    with _cache_lock:
        value = _score_cache.get(key)
        if value is not None:
            _score_cache.move_to_end(key)
        return value


def _cache_put(key: str, value: float) -> None:
    with _cache_lock:
        _score_cache[key] = value
        _score_cache.move_to_end(key)
        while len(_score_cache) > settings.RERANK_CACHE_SIZE:
            _score_cache.popitem(last=False)


def clear_cache() -> None:
    """索引变更后打分缓存可能过期，清掉。"""
    with _cache_lock:
        _score_cache.clear()


def rerank(query: str, docs: list[dict], top_k: int) -> list[dict]:
    """
    对候选文档重排序，返回前 top_k 条，每项新增 "rerank_score"。
    docs 每项需有 "text"；可选 "score"（向量相似度），重排不可用时按它降序截断。
    """
    if not docs:
        return []

    docs = docs[: settings.RERANK_MAX_CANDIDATES]

    texts = [d["text"][: settings.RERANK_MAX_CHARS] for d in docs]
    keys = [_cache_key(query, text) for text in texts]

    scores: list[float | None] = [None] * len(docs)
    miss_index: list[int] = []
    miss_passages: list[str] = []
    for i, key in enumerate(keys):
        cached = _cache_get(key)
        if cached is None:
            miss_index.append(i)
            miss_passages.append(texts[i])
        else:
            scores[i] = cached

    if miss_passages:
        computed = _score(query, miss_passages)
        if not computed:
            # 重排不可用，退回 RRF / 向量分数排序
            docs.sort(
                key=lambda d: d.get("score") or d.get("rrf_score") or 0.0,
                reverse=True,
            )
            return docs[:top_k]
        for i, value in zip(miss_index, computed):
            scores[i] = value
            _cache_put(keys[i], value)

    for d, s in zip(docs, scores):
        d["rerank_score"] = float(s or 0.0)

    docs.sort(key=lambda d: d.get("rerank_score", 0.0), reverse=True)
    return docs[:top_k]
