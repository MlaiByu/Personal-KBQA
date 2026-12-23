import json

from app.config import settings
from app.routers import learning
from app.schemas import (
    CorrectionRequest,
    FeedbackRequest,
    FeedbackResolveRequest,
    IngestResult,
)


def test_feedback_appends_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    req = FeedbackRequest(
        turn_id="t1",
        session_id="s1",
        verdict="down",
        reason="没查到依据",
        question="RAG 是什么？",
        answer="回答" * 10,
        citations=[
            {"id": "x", "source": "a.md", "title": "A", "chunk_index": 1, "text": "很长的原文"},
        ],
        model="test-model",
    )

    result = learning.save_feedback(req)

    assert result.ok is True
    lines = (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["verdict"] == "down"
    assert record["reason"] == "没查到依据"
    assert record["question"] == "RAG 是什么？"
    assert record["citations"] == [{"source": "a.md", "title": "A", "chunk_index": 1}]
    assert record["turn_id"] == "t1"


def _record(turn_id, verdict, reason="", question="问题"):
    return {
        "ts": "2026-12-23T10:00:00",
        "turn_id": turn_id,
        "session_id": "s1",
        "verdict": verdict,
        "reason": reason,
        "question": question,
        "answer": "答案",
        "standalone_query": question,
        "citations": [],
        "model": "m",
    }


def test_feedback_list_dedupes_and_hides_resolved(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    records = [
        _record("t1", "down", "没查到依据"),
        _record("t1", "up"),          # 同一 turn 最后是点赞，不再算待改进
        _record("t2", "down", "答非所问"),
        _record("t2", "down", "内容有误"),  # 取最新原因
        _record("t3", "down", "内容过时"),
    ]
    (tmp_path / "feedback.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    listed = learning.list_feedback()
    assert {item.turn_id for item in listed.items} == {"t2", "t3"}
    t2 = next(item for item in listed.items if item.turn_id == "t2")
    assert t2.reason == "内容有误"

    learning.resolve_feedback(FeedbackResolveRequest(turn_id="t2", status="ignored"))
    listed = learning.list_feedback()
    assert [item.turn_id for item in listed.items] == ["t3"]

    status = json.loads((tmp_path / "feedback_status.json").read_text(encoding="utf-8"))
    assert status["t2"]["status"] == "ignored"


def test_correction_writes_markdown_and_ingests(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(settings, "DOCS_DIR", tmp_path / "docs")
    calls = []

    def fake_ingest(paths, rebuild=False, defer_bm25=False):
        calls.append((paths, rebuild, defer_bm25))
        return IngestResult(
            files=1, chunks=2, skipped=0, total_chunks=2, took_ms=1.0,
            details=["已入库"],
        )

    monkeypatch.setattr(learning, "ingest", fake_ingest)
    (tmp_path / "feedback.jsonl").write_text(
        json.dumps(_record("t1", "down", "内容有误"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert [item.turn_id for item in learning.list_feedback().items] == ["t1"]

    result = learning.write_correction(CorrectionRequest(
        question="RAG 是什么？",
        answer="检索增强生成。",
        note="补充说明",
        turn_id="t1",
    ))

    assert result.ok is True
    assert result.source.startswith("corrections/")
    path = tmp_path / "docs" / result.source
    content = path.read_text(encoding="utf-8")
    assert "## 问题" in content
    assert "RAG 是什么？" in content
    assert "## 标准答案" in content
    assert "检索增强生成。" in content
    assert "## 备注" in content
    assert "补充说明" in content
    assert calls == [([result.source], False, True)]
    assert learning.list_feedback().items == []  # 反馈被自动标为已解决
    status = json.loads((tmp_path / "feedback_status.json").read_text(encoding="utf-8"))
    assert status["t1"]["status"] == "resolved"
