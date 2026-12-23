"""向量库访问层：封装 Chroma 客户端与集合操作。"""
from __future__ import annotations

import threading
import time

import chromadb
from chromadb.config import Settings as ChromaSettings

from ..config import settings

_client: chromadb.ClientAPI | None = None
_lock = threading.Lock()

_STATS_TTL = 120.0
_stats_cache: tuple[float, tuple[int, int]] | None = None
_stats_lock = threading.Lock()


def get_client() -> chromadb.ClientAPI:
    """按 CHROMA_MODE 连接独立的 Chroma 服务，或在进程内嵌打开 SQLite。"""
    global _client
    if _client is None:
        if settings.CHROMA_MODE == "http":
            _client = _connect_http()
        else:
            settings.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
            _client = chromadb.PersistentClient(
                path=str(settings.CHROMA_DIR),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
    return _client


def _connect_http() -> chromadb.ClientAPI:
    """独立服务刚启动时可能还没就绪，这里做有限次重试。"""
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            client = chromadb.HttpClient(
                host=settings.CHROMA_HOST,
                port=settings.CHROMA_PORT,
                ssl=settings.CHROMA_SSL,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            client.heartbeat()
            return client
        except Exception as e:
            last_error = e
            time.sleep(min(2 ** attempt * 0.5, 4))
    raise RuntimeError(
        f"无法连接 Chroma 服务 {settings.CHROMA_HOST}:{settings.CHROMA_PORT}：{last_error}"
    )


def backend_label() -> str:
    if settings.CHROMA_MODE == "http":
        return f"http://{settings.CHROMA_HOST}:{settings.CHROMA_PORT}"
    return "embedded"


def get_collection():
    """获取（必要时创建）余弦距离的知识库集合。"""
    return get_client().get_or_create_collection(
        name=settings.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection():
    """删除并重建集合，用于全量重建索引。"""
    with _lock:
        try:
            get_client().delete_collection(settings.CHROMA_COLLECTION)
        except Exception:
            pass
    invalidate_stats()
    return get_collection()


def upsert_chunks(
    ids: list[str],
    texts: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
) -> None:
    if not ids:
        return
    with _lock:
        get_collection().upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
    invalidate_stats()


def delete_by_source(source: str) -> int:
    """删除某个来源的全部片段，返回删除的片段数。"""
    with _lock:
        try:
            collection = get_collection()
            existing = collection.get(where={"source": source}, include=[])
            ids = existing.get("ids") or []
            if ids:
                collection.delete(ids=ids)
            invalidate_stats()
            return len(ids)
        except Exception as e:  # 集合为空或过滤无匹配时可能报错
            print(f"[warn] 删除索引失败 {source}: {e}")
            return 0


def count() -> int:
    return get_collection().count()


_count_cache: tuple[float, int] | None = None
_COUNT_TTL = 5.0


def count_cached(ttl: float = _COUNT_TTL) -> int:
    """检索只需要一个上界，短 TTL 缓存避免每次查询多一次网络往返。"""
    global _count_cache
    now = time.monotonic()
    if _count_cache is not None and now - _count_cache[0] < ttl:
        return _count_cache[1]
    value = count()
    _count_cache = (now, value)
    return value


def fetched_all() -> tuple[list[str], list[str], list[dict]]:
    """取出全部片段，供 BM25 内存索引构建使用。"""
    result = get_collection().get(include=["documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return ids, documents, metadatas


def get_by_source(source: str) -> tuple[list[str], list[dict]]:
    """只取出某份资料的分段，供资料架预览使用。"""
    result = get_collection().get(
        where={"source": source},
        include=["documents", "metadatas"],
    )
    return result.get("documents") or [], result.get("metadatas") or []


def stats() -> tuple[int, int]:
    """返回（文档数，片段数）。只取元数据，避免拉取全部正文。"""
    result = get_collection().get(include=["metadatas"])
    ids = result.get("ids") or []
    metadatas = result.get("metadatas") or []
    sources = set()
    for meta in metadatas:
        if not meta or not meta.get("source"):
            continue
        source = str(meta["source"])
        # 纠错块不计入资料架文档数
        if meta.get("kind") == "correction" or source.startswith("corrections/"):
            continue
        sources.add(source)
    return len(sources), len(ids)


def invalidate_stats() -> None:
    """索引变化后让统计缓存立即失效。"""
    global _stats_cache, _count_cache
    with _stats_lock:
        _stats_cache = None
    _count_cache = None


def stats_cached(ttl: float = _STATS_TTL) -> tuple[int, int]:
    """带 TTL 的统计缓存，供健康检查等高频调用使用。"""
    global _stats_cache
    now = time.monotonic()
    with _stats_lock:
        if _stats_cache is not None and now - _stats_cache[0] < ttl:
            return _stats_cache[1]
        value = stats()
        _stats_cache = (now, value)
        return value
