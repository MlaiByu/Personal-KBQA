"""检索：向量召回 + BM25 召回，RRF 融合后用重排模型精选。"""
from __future__ import annotations

import math
import re
import threading
from collections import Counter

from ..config import settings
from . import keyword, store
from .embedding import embed_query
from .reranker import rerank

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile("[一-鿿]+")

# 纠错块加权与同源条数上限：避免错答案抢占 top_k，也避免 top_k 全是同一篇相邻块
CORRECTION_BOOST = 0.15
MAX_PER_SOURCE = 2


def _kind_of(meta: dict | None, source: str = "") -> str:
    kind = (meta or {}).get("kind")
    if kind:
        return str(kind)
    return "correction" if str(source).startswith("corrections/") else "document"


# ---------------------------------------------------------------- 分词

def tokenize(text: str) -> list[str]:
    """轻量中英文分词：英文/数字按词，中文按二元组（单字保持单字）。"""
    text = text.lower()
    tokens = _WORD_RE.findall(text)
    for segment in _CJK_RE.findall(text):
        if len(segment) == 1:
            tokens.append(segment)
        else:
            tokens.extend(segment[i:i + 2] for i in range(len(segment) - 1))
    return tokens


# ---------------------------------------------------------------- BM25

class BM25Index:
    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_count = len(docs)
        self.doc_len = [len(d["tokens"]) for d in docs]
        self.avg_len = (sum(self.doc_len) / self.doc_count) if self.doc_count else 0.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d["tokens"]))
        self.idf = {
            term: math.log(1 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int) -> list[dict]:
        tokens = tokenize(query)
        if not tokens or not self.doc_count:
            return []
        scores: list[tuple[float, int]] = []
        for i, doc in enumerate(self.docs):
            tf = doc["tf"]
            dl = self.doc_len[i]
            norm = self.k1 * (1 - self.b + self.b * dl / self.avg_len) if self.avg_len else self.k1
            score = 0.0
            for term in tokens:
                freq = tf.get(term)
                if not freq:
                    continue
                score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / (freq + norm)
            if score > 0:
                scores.append((score, i))
        scores.sort(reverse=True)
        hits = []
        for score, i in scores[:top_k]:
            doc = self.docs[i]
            hits.append({
                "id": doc["id"],
                "text": doc["text"],
                "source": doc["source"],
                "title": doc["title"],
                "section": doc.get("section", ""),
                "kind": doc.get("kind") or _kind_of(None, doc["source"]),
                "chunk_index": doc["chunk_index"],
                "bm25_score": score,
            })
        return hits


_bm25: BM25Index | None = None
_bm25_dirty = True
_bm25_lock = threading.Lock()


def _build_bm25() -> BM25Index:
    ids, documents, metadatas = store.fetched_all()
    docs = []
    for id_, text, meta in zip(ids, documents, metadatas):
        meta = meta or {}
        tokens = tokenize(text or "")
        source = meta.get("source", "")
        docs.append({
            "id": id_,
            "text": text or "",
            "source": source,
            "title": meta.get("title"),
            "section": meta.get("section") or "",
            "kind": _kind_of(meta, source),
            "chunk_index": int(meta.get("chunk_index", 0)),
            "tokens": tokens,
            "tf": Counter(tokens),
        })
    return BM25Index(docs)


def rebuild_bm25() -> None:
    """从向量库全量重建关键词索引（启动、命令行入库后调用）。

    BM25_BACKEND=es 时索引在 Elasticsearch 里，由入库时双写维护，这里只需确保索引存在。
    """
    global _bm25, _bm25_dirty
    if keyword.enabled():
        keyword.ensure_index()
        return
    with _bm25_lock:
        _bm25 = _build_bm25()
        _bm25_dirty = False


def mark_bm25_dirty() -> None:
    """标记 BM25 需要重建；下次检索时统一重建，避免批量上传反复重算。"""
    global _bm25_dirty
    if keyword.enabled():
        return
    _bm25_dirty = True


def ensure_bm25() -> None:
    """检索前确保关键词索引可用，脏标记只触发一次重建。"""
    global _bm25, _bm25_dirty
    if keyword.enabled():
        keyword.ensure_index()
        return
    if _bm25 is not None and not _bm25_dirty:
        return
    with _bm25_lock:
        if _bm25 is None or _bm25_dirty:
            _bm25 = _build_bm25()
            _bm25_dirty = False


def bm25_ready() -> bool:
    if keyword.enabled():
        return keyword.ready()
    return _bm25 is not None


# ---------------------------------------------------------------- 召回

def _vector_search(query_vector: list[float], top_k: int) -> list[dict]:
    total = store.count_cached()
    if total == 0:
        return []
    result = store.get_collection().query(
        query_embeddings=[query_vector],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    hits = []
    for id_, text, meta, distance in zip(ids, documents, metadatas, distances):
        meta = meta or {}
        source = meta.get("source", "")
        similarity = 1.0 - float(distance)  # 集合使用 cosine 距离
        hits.append({
            "id": id_,
            "text": text or "",
            "source": source,
            "title": meta.get("title"),
            "section": meta.get("section") or "",
            "kind": _kind_of(meta, source),
            "chunk_index": int(meta.get("chunk_index", 0)),
            "vector_score": similarity,
        })
    return hits


def _bm25_search(query: str, top_k: int) -> list[dict]:
    if keyword.enabled():
        return keyword.search(query, top_k)
    index = _bm25
    if index is None:
        return []
    return index.search(query, top_k)


def _fuse(result_lists: list[list[dict]], rrf_k: int) -> list[dict]:
    """Reciprocal Rank Fusion：综合多路召回的排名。"""
    merged: dict[str, dict] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            item = merged.get(hit["id"])
            if item is None:
                item = dict(hit)
                item["rrf_score"] = 0.0
                merged[hit["id"]] = item
            item["rrf_score"] += 1.0 / (rrf_k + rank)
            for key in ("vector_score", "bm25_score"):
                if hit.get(key) is not None:
                    item[key] = hit[key]
    return sorted(merged.values(), key=lambda d: d["rrf_score"], reverse=True)


def _recall(query: str, allowed_sources: list[str] | None = None) -> list[dict]:
    """向量 + BM25 双路召回并 RRF 融合；限定范围时放大召回后再过滤。"""
    allowed = {str(s) for s in (allowed_sources or []) if s}
    factor = 2 if allowed else 1

    query_vector = embed_query(query)
    vector_hits = _vector_search(query_vector, settings.VECTOR_TOP_K * factor)

    ensure_bm25()
    bm25_hits = _bm25_search(query, settings.BM25_TOP_K * factor)

    if allowed:
        vector_hits = [hit for hit in vector_hits if hit.get("source") in allowed]
        bm25_hits = [hit for hit in bm25_hits if hit.get("source") in allowed]

    return _fuse([vector_hits, bm25_hits], settings.RRF_K)


def _limit_per_source(items: list[dict], limit: int) -> list[dict]:
    """按 source 限流，保留排序靠前的片段，避免同一篇资料占满结果。"""
    counts: Counter[str] = Counter()
    kept: list[dict] = []
    for item in items:
        source = str(item.get("source") or "")
        if counts[source] >= limit:
            continue
        counts[source] += 1
        kept.append(item)
    return kept


def _to_result(item: dict) -> dict:
    return {
        "id": item["id"],
        "text": item["text"],
        "source": item["source"],
        "title": item.get("title"),
        "section": item.get("section") or "",
        "kind": item.get("kind") or _kind_of(None, item.get("source", "")),
        "chunk_index": item.get("chunk_index", 0),
        "score": item.get("rerank_score", item.get("rrf_score")),
        "vector_score": item.get("vector_score"),
        "bm25_score": item.get("bm25_score"),
    }


def retrieve(
    query: str,
    top_k: int | None = None,
    use_rerank: bool = True,
    allowed_sources: list[str] | None = None,
) -> list[dict]:
    """混合检索入口，返回按相关性排序的知识片段。"""
    final_k = top_k or settings.RERANK_TOP_N

    candidates = _recall(query, allowed_sources)
    if not candidates:
        return []

    if use_rerank:
        has_correction = any(item.get("kind") == "correction" for item in candidates)
        # 有纠错候选时多取一些候选，加权后再截断，避免纠错块在重排阶段被提前丢掉
        rerank_k = settings.RERANK_MAX_CANDIDATES if has_correction else final_k
        ranked = rerank(query, candidates, rerank_k)
        # 重排可用时，过滤明显不相关的片段；重排不可用时不做过滤
        if ranked and "rerank_score" in ranked[0]:
            for item in ranked:
                if item.get("kind") == "correction":
                    item["rerank_score"] = float(item.get("rerank_score") or 0.0) + CORRECTION_BOOST
            ranked.sort(key=lambda d: d.get("rerank_score", 0.0), reverse=True)
            ranked = [
                item for item in ranked
                if item.get("rerank_score", 0.0) >= settings.RERANK_MIN_SCORE
            ]
    else:
        ranked = candidates[:final_k]

    ranked = _limit_per_source(ranked, MAX_PER_SOURCE)[:final_k]
    return [_to_result(item) for item in ranked]


def retrieve_near_misses(
    query: str,
    limit: int = 2,
    allowed_sources: list[str] | None = None,
) -> list[dict]:
    """无结果兜底：返回最接近的低分片段，只用于展示，不喂给大模型。"""
    candidates = _recall(query, allowed_sources)
    if not candidates:
        return []
    try:
        ranked = rerank(
            query,
            candidates,
            min(len(candidates), settings.RERANK_MAX_CANDIDATES),
        )
    except Exception:
        ranked = candidates
    if ranked and "rerank_score" in ranked[0]:
        ranked.sort(key=lambda d: d.get("rerank_score", 0.0), reverse=True)
    ranked = _limit_per_source(ranked, MAX_PER_SOURCE)[:limit]
    return [_to_result(item) for item in ranked]
