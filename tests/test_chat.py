import asyncio

from app.routers import chat
from app.routers.chat import (
    _append_citation_hint,
    _build_suggestions,
    _extractive_answer,
    _sanitize_citations,
    _sse,
)
from app.schemas import ChatRequest


def test_sanitize_citations_drops_out_of_range():
    assert _sanitize_citations("结论 [1]，另见 [4] 和 [0]。", 3) == "结论 [1]，另见  和 。"


def test_sanitize_citations_keeps_boundary():
    assert _sanitize_citations("边界 [3]", 3) == "边界 [3]"
    assert _sanitize_citations("越界 [4]", 3) == "越界 "


def test_citation_hint_added_only_when_needed():
    hits = [{"text": "x"}]
    assert _append_citation_hint("有引用 [1]。", hits) == "有引用 [1]。"
    assert _append_citation_hint("没有引用。", hits).endswith("请结合下方来源核对。）")
    assert _append_citation_hint("没有引用。", []) == "没有引用。"
    assert _append_citation_hint("知识库中没有找到相关内容。", hits) == "知识库中没有找到相关内容。"


def test_sse_preserves_chinese_and_event_name():
    raw = _sse("delta", {"text": "你好"})
    assert raw.startswith("event: delta\n")
    assert "你好" in raw
    assert raw.endswith("\n\n")


def test_extractive_answer_formats_citations():
    hits = [
        {"title": "文档A", "source": "a.md", "text": "第一段内容"},
        {"title": "", "source": "notes/b.md", "text": "第二段内容"},
    ]
    answer = _extractive_answer(hits)
    assert "仅检索模式" in answer
    assert "[1] 《文档A》" in answer
    assert "第一段内容" in answer
    assert "[2] 《b》" in answer
    assert "第二段内容" in answer


def test_build_suggestions_uses_titles_and_sections():
    hits = [
        {"title": "RAG 流程", "section": "RAG 流程 > 索引阶段", "source": "a.md"},
        {"title": "重排说明", "section": "重排说明 > 打分", "source": "b.md"},
    ]
    suggestions = _build_suggestions(hits)
    assert 2 <= len(suggestions) <= 3
    assert any("《RAG 流程》" in item for item in suggestions)
    assert any("索引阶段" in item for item in suggestions)
    assert len(set(suggestions)) == len(suggestions)
    # 即使只有一篇命中、没有章节，也至少给出 2 个追问
    assert len(_build_suggestions([{"title": "唯一文档", "source": "a.md"}])) >= 2


def _collect_sse(response) -> str:
    async def collect():
        parts = []
        async for chunk in response.body_iterator:
            parts.append(chunk if isinstance(chunk, str) else chunk.decode("utf-8"))
        return "".join(parts)

    return asyncio.run(collect())


def test_stream_falls_back_to_extractive_on_llm_error(monkeypatch):
    async def fake_standalone(question, history):
        return question

    async def fake_stream(question, hits, history):
        raise chat.llm.LLMError("boom")
        yield ""  # pragma: no cover

    hit = {
        "id": "1", "text": "片段正文", "source": "a.md", "title": "文档A",
        "section": "章节", "kind": "document", "chunk_index": 0,
    }
    monkeypatch.setattr(chat.conversation, "standalone_query", fake_standalone)
    monkeypatch.setattr(chat, "retrieve", lambda *args, **kwargs: [hit])
    monkeypatch.setattr(chat.llm, "is_configured", lambda: True)
    monkeypatch.setattr(chat.llm, "current_model", lambda: "test-model")
    monkeypatch.setattr(chat.llm, "stream_complete", fake_stream)

    response = asyncio.run(chat.chat_stream(ChatRequest(question="问题")))
    raw = _collect_sse(response)

    assert "event: meta" in raw
    assert '"model": "test-model"' in raw
    assert '"context_chars": 4' in raw
    assert "event: mode" in raw and '"mode": "extractive"' in raw
    assert "仅检索模式" in raw
    assert "片段正文" in raw
    assert "event: error" not in raw


def test_stream_extractive_when_llm_not_configured(monkeypatch):
    async def fake_standalone(question, history):
        return question

    hit = {
        "id": "1", "text": "片段正文", "source": "a.md", "title": "文档A",
        "section": "", "kind": "document", "chunk_index": 0,
    }
    monkeypatch.setattr(chat.conversation, "standalone_query", fake_standalone)
    monkeypatch.setattr(chat, "retrieve", lambda *args, **kwargs: [hit])
    monkeypatch.setattr(chat.llm, "is_configured", lambda: False)
    monkeypatch.setattr(chat.llm, "current_model", lambda: "")

    response = asyncio.run(chat.chat_stream(ChatRequest(question="问题")))
    raw = _collect_sse(response)

    assert '"mode": "extractive"' in raw
    assert '"context_chars": 0' in raw
    assert "仅检索模式" in raw
    assert "片段正文" in raw
