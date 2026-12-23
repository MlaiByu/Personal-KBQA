import asyncio

from app.config import settings
from app.services import conversation, llm


def test_trim_history_keeps_recent_and_drops_leading_assistant(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_MAX_MESSAGES", 4)
    monkeypatch.setattr(settings, "HISTORY_MAX_CHARS", 1000)
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
    ]

    assert conversation.trim_history(history) == [
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
    ]


def test_trim_history_respects_char_budget(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_MAX_MESSAGES", 10)
    monkeypatch.setattr(settings, "HISTORY_MAX_CHARS", 10)
    history = [
        {"role": "user", "content": "12345"},
        {"role": "assistant", "content": "abcde"},
        {"role": "user", "content": "67890"},
    ]

    assert conversation.trim_history(history) == [
        {"role": "user", "content": "67890"},
    ]


def test_trim_history_truncates_single_long_message(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_MAX_MESSAGES", 10)
    monkeypatch.setattr(settings, "HISTORY_MAX_CHARS", 5)

    assert conversation.trim_history([
        {"role": "user", "content": "123456789"},
    ]) == [{"role": "user", "content": "12345"}]


def test_standalone_query_without_history_returns_original(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_REWRITE", True)
    assert asyncio.run(conversation.standalone_query("原问题", [])) == "原问题"


def test_standalone_query_disabled(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_REWRITE", False)
    history = [{"role": "user", "content": "之前"}]
    assert asyncio.run(
        conversation.standalone_query("那它的端口呢？", history)
    ) == "那它的端口呢？"


def test_standalone_query_rewrites_and_strips_prefix(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_REWRITE", True)
    monkeypatch.setattr(llm, "is_configured", lambda: True)

    async def fake_generate(*args, **kwargs):
        return "改写后的问题：独立问题"

    monkeypatch.setattr(llm, "generate", fake_generate)
    history = [
        {"role": "user", "content": "白露项目的端口是多少"},
        {"role": "assistant", "content": "8080"},
    ]

    assert asyncio.run(
        conversation.standalone_query("那它的端口呢？", history)
    ) == "独立问题"


def test_standalone_query_falls_back_on_llm_error(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_REWRITE", True)
    monkeypatch.setattr(llm, "is_configured", lambda: True)

    async def fake_generate(*args, **kwargs):
        raise llm.LLMError("boom")

    monkeypatch.setattr(llm, "generate", fake_generate)
    history = [
        {"role": "user", "content": "之前"},
        {"role": "assistant", "content": "回答"},
    ]

    assert asyncio.run(
        conversation.standalone_query("追问", history)
    ) == "追问"
