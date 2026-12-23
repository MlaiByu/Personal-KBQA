"""关键词检索后端：Elasticsearch。

本地 BM25 实现留在 retriever.py 里；BM25_BACKEND=es 时改走这里。
中文用 ES 内置的 cjk 分析器（CJK 二元组），与本地分词策略一致，不需要装 IK。
"""
from __future__ import annotations

import json
import threading

import httpx

from ..config import settings

_client: httpx.Client | None = None
_client_lock = threading.Lock()
_index_ready = False


def enabled() -> bool:
    return settings.BM25_BACKEND == "es"


def _client_or_create() -> httpx.Client:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = httpx.Client(
                    base_url=settings.ES_URL,
                    timeout=settings.ES_TIMEOUT,
                    headers={"Content-Type": "application/json"},
                )
    return _client


_MAPPING = {
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {
        "properties": {
            # cjk 分析器按字符二元组切分，英文按单词，和本地 tokenize 等价
            "text": {"type": "text", "analyzer": "cjk", "search_analyzer": "cjk"},
            "source": {"type": "keyword"},
            "title": {"type": "keyword"},
            "section": {"type": "keyword"},
            "kind": {"type": "keyword"},
            "chunk_index": {"type": "integer"},
        }
    },
}


def ensure_index() -> None:
    """索引不存在就按固定 mapping 建好；已存在则不做任何改动。"""
    global _index_ready
    if _index_ready:
        return
    client = _client_or_create()
    if client.head(f"/{settings.ES_INDEX}").status_code == 404:
        response = client.put(f"/{settings.ES_INDEX}", json=_MAPPING)
        # 并发建索引时可能被别人抢先建好，这种情况按成功处理
        if response.status_code >= 400 and "already_exists" not in response.text:
            response.raise_for_status()
    _index_ready = True


def ready() -> bool:
    try:
        return _client_or_create().get("/_cluster/health").status_code == 200
    except Exception:
        return False


def count() -> int:
    ensure_index()
    response = _client_or_create().get(f"/{settings.ES_INDEX}/_count")
    response.raise_for_status()
    return int(response.json().get("count", 0))


def index_chunks(ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
    """批量写入片段，refresh=true 保证入库后立刻可检索。"""
    if not ids:
        return
    ensure_index()
    lines: list[str] = []
    for id_, text, meta in zip(ids, texts, metadatas):
        meta = meta or {}
        lines.append(json.dumps(
            {"index": {"_index": settings.ES_INDEX, "_id": id_}},
            ensure_ascii=False,
        ))
        source = meta.get("source", "")
        lines.append(json.dumps({
            "text": text,
            "source": source,
            "title": meta.get("title") or "",
            "section": meta.get("section") or "",
            "kind": meta.get("kind")
            or ("correction" if str(source).startswith("corrections/") else "document"),
            "chunk_index": int(meta.get("chunk_index", 0)),
        }, ensure_ascii=False))
    payload = "\n".join(lines) + "\n"
    response = _client_or_create().post(
        "/_bulk?refresh=true",
        content=payload.encode("utf-8"),
        headers={"Content-Type": "application/x-ndjson"},
    )
    response.raise_for_status()
    if response.json().get("errors"):
        print(f"[warn] ES 批量写入存在失败项：{settings.ES_INDEX}")


def delete_by_source(source: str) -> int:
    """按来源删除全部片段，返回删除数。"""
    ensure_index()
    response = _client_or_create().post(
        f"/{settings.ES_INDEX}/_delete_by_query?refresh=true&conflicts=proceed",
        json={"query": {"term": {"source": source}}},
    )
    if response.status_code == 404:
        return 0
    response.raise_for_status()
    return int(response.json().get("deleted", 0))


def reset() -> None:
    """全量重建前清空索引。"""
    global _index_ready
    client = _client_or_create()
    client.delete(f"/{settings.ES_INDEX}")
    _index_ready = False
    ensure_index()


def search(query: str, top_k: int) -> list[dict]:
    """BM25 关键词召回，返回结构与本地实现保持一致。"""
    if not query.strip():
        return []
    ensure_index()
    response = _client_or_create().post(
        f"/{settings.ES_INDEX}/_search",
        json={
            "size": top_k,
            "query": {"match": {"text": {"query": query}}},
            "_source": ["text", "source", "title", "section", "kind", "chunk_index"],
        },
    )
    response.raise_for_status()
    hits = []
    for hit in response.json().get("hits", {}).get("hits", []):
        source = hit.get("_source") or {}
        src = source.get("source", "")
        hits.append({
            "id": hit["_id"],
            "text": source.get("text", ""),
            "source": src,
            "title": source.get("title") or None,
            "section": source.get("section") or "",
            "kind": source.get("kind")
            or ("correction" if str(src).startswith("corrections/") else "document"),
            "chunk_index": int(source.get("chunk_index", 0)),
            "bm25_score": float(hit.get("_score") or 0.0),
        })
    return hits
