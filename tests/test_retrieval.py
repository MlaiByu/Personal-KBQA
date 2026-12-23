import math
from collections import Counter

from app.config import settings
from app.services import retriever
from app.services.retriever import BM25Index, _fuse, _limit_per_source, tokenize


def test_tokenize_mixed_text():
    assert tokenize("Python3 世界") == ["python3", "世界"]
    assert tokenize("中") == ["中"]
    assert tokenize("中华人民共和国") == ["中华", "华人", "人民", "民共", "共和", "和国"]


def _bm25_doc(id_: str, text: str) -> dict:
    tokens = tokenize(text)
    return {
        "id": id_,
        "text": text,
        "source": f"{id_}.md",
        "title": id_,
        "chunk_index": 0,
        "tokens": tokens,
        "tf": Counter(tokens),
    }


def test_bm25_ranks_matching_document():
    index = BM25Index([
        _bm25_doc("a", "数据库使用 PostgreSQL 保存会话"),
        _bm25_doc("b", "前端使用 Vue3 和 Element Plus"),
    ])
    hits = index.search("PostgreSQL", top_k=2)
    assert hits
    assert hits[0]["id"] == "a"
    assert hits[0]["bm25_score"] > 0


def test_bm25_empty_query_and_no_match():
    index = BM25Index([_bm25_doc("a", "只有这些内容")])
    assert index.search("", 3) == []
    assert index.search("PostgreSQL", 3) == []


def test_fuse_deduplicates_and_rewards_multiple_recalls():
    vector_hits = [
        {"id": "a", "text": "A", "source": "a.md", "vector_score": 0.9},
        {"id": "b", "text": "B", "source": "b.md", "vector_score": 0.8},
    ]
    bm25_hits = [
        {"id": "b", "text": "B", "source": "b.md", "bm25_score": 3.0},
        {"id": "c", "text": "C", "source": "c.md", "bm25_score": 2.0},
    ]

    fused = _fuse([vector_hits, bm25_hits], rrf_k=60)

    assert [item["id"] for item in fused] == ["b", "a", "c"]
    assert fused[0]["vector_score"] == 0.8
    assert fused[0]["bm25_score"] == 3.0
    assert math.isclose(fused[0]["rrf_score"], 1 / 62 + 1 / 61)


def _hit(id_: str, source: str, kind: str = "document") -> dict:
    return {"id": id_, "text": id_, "source": source, "title": id_, "kind": kind}


def test_limit_per_source_caps_same_source():
    items = [_hit(f"a{i}", "a.md") for i in range(4)] + [_hit("b1", "b.md")]
    kept = _limit_per_source(items, 2)
    assert [item["id"] for item in kept] == ["a0", "a1", "b1"]


def test_retrieve_boosts_correction_and_limits_source(monkeypatch):
    candidates = [
        _hit("a1", "a.md"),
        _hit("a2", "a.md"),
        _hit("a3", "a.md"),
        _hit("c1", "corrections/q.md", kind="correction"),
    ]
    scores = {"a1": 0.9, "a2": 0.8, "a3": 0.7, "c1": 0.6}
    seen_top_k = []

    monkeypatch.setattr(retriever, "_recall", lambda query, allowed=None: candidates)

    def fake_rerank(query, docs, top_k):
        seen_top_k.append(top_k)
        ranked = []
        for doc in docs:
            item = dict(doc)
            item["rerank_score"] = scores[doc["id"]]
            ranked.append(item)
        ranked.sort(key=lambda d: d["rerank_score"], reverse=True)
        return ranked[:top_k]

    monkeypatch.setattr(retriever, "rerank", fake_rerank)
    monkeypatch.setattr(settings, "RERANK_MAX_CANDIDATES", 8)
    monkeypatch.setattr(settings, "RERANK_MIN_SCORE", 0.1)

    results = retriever.retrieve("q", top_k=3)

    # 有纠错候选时按 RERANK_MAX_CANDIDATES 重排，加权后进入最终结果
    assert seen_top_k == [8]
    assert [item["id"] for item in results] == ["a1", "a2", "c1"]
    correction = results[-1]
    assert correction["kind"] == "correction"
    assert math.isclose(correction["score"], 0.6 + retriever.CORRECTION_BOOST)


def test_recall_expands_and_filters_allowed_sources(monkeypatch):
    vector_top = []
    bm25_top = []

    monkeypatch.setattr(retriever, "embed_query", lambda query: [0.1])
    monkeypatch.setattr(
        retriever,
        "_vector_search",
        lambda vec, top_k: (vector_top.append(top_k) or [
            _hit("a1", "a.md"), _hit("b1", "b.md"),
        ]),
    )
    monkeypatch.setattr(retriever, "ensure_bm25", lambda: None)
    monkeypatch.setattr(
        retriever,
        "_bm25_search",
        lambda query, top_k: (bm25_top.append(top_k) or [
            _hit("a1", "a.md"), _hit("b1", "b.md"),
        ]),
    )
    monkeypatch.setattr(settings, "VECTOR_TOP_K", 6)
    monkeypatch.setattr(settings, "BM25_TOP_K", 6)

    candidates = retriever._recall("q", ["a.md"])

    assert vector_top == [12]
    assert bm25_top == [12]
    assert {item["source"] for item in candidates} == {"a.md"}
    assert {item["id"] for item in candidates} == {"a1"}
