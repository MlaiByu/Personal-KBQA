"""多轮对话：历史预算裁剪 + 检索查询改写。"""
from __future__ import annotations

import re

from ..config import settings
from . import llm

REWRITE_SYSTEM = (
    "你是检索查询改写器。根据对话历史，把用户的最新问题改写成一条不依赖上下文、"
    "可以直接用于检索知识库的独立问题。要求：保留原问题的意图和关键实体；"
    "如果最新问题本身已经完整，就原样输出；只输出改写后的问题，"
    "不要解释，不要加引号，不要换行。"
)

_PREFIX_RE = re.compile(r"^(改写后的问题|独立问题|问题)[：:]\s*")

# 出现这些词才可能是在指代上文；否则完整问题没必要花一次模型调用去改写
_REFERENCE_RE = re.compile(r"(它|他们|这个|那个|这些|那些|该|其|上面|上述|刚才|前面|这句|那段)")
_SHORT_QUERY_CHARS = 12


def _needs_rewrite(question: str) -> bool:
    """短问题或带指代信号才改写，避免每个追问都多一次模型往返。"""
    q = question.strip()
    if len(q) <= _SHORT_QUERY_CHARS:
        return True
    return bool(_REFERENCE_RE.search(q))


def trim_history(
    history: list[dict],
    max_messages: int | None = None,
    max_chars: int | None = None,
) -> list[dict]:
    """从最近的消息往前保留，控制在条数和总字符预算内。

    截断后如果开头是助手消息（找不到对应的用户提问），直接丢弃。
    """
    max_messages = settings.HISTORY_MAX_MESSAGES if max_messages is None else max_messages
    max_chars = settings.HISTORY_MAX_CHARS if max_chars is None else max_chars

    kept: list[dict] = []
    total = 0
    for item in reversed(history):
        if len(kept) >= max_messages:
            break
        content = str(item.get("content", ""))
        if not kept and len(content) > max_chars:
            content = content[:max_chars]
        if kept and total + len(content) > max_chars:
            break
        kept.append({"role": item.get("role", "user"), "content": content})
        total += len(content)

    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept


def _format_history(history: list[dict]) -> str:
    return "\n".join(
        f"{'用户' if item['role'] == 'user' else '助手'}：{item['content']}"
        for item in history
    )


async def standalone_query(question: str, history: list[dict]) -> str:
    """把省略指代的追问改写成可独立检索的问题；失败时退回原问题。"""
    if not history or not settings.QUERY_REWRITE or not llm.is_configured():
        return question
    if not _needs_rewrite(question):
        return question

    recent = trim_history(history, max_messages=6, max_chars=2000)
    if not recent:
        return question

    prompt = (
        f"对话历史：\n{_format_history(recent)}\n\n"
        f"最新问题：{question}\n\n改写后的问题："
    )
    try:
        rewritten = await llm.generate(
            [
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=200,
        )
    except llm.LLMError:
        return question

    rewritten = rewritten.strip()
    rewritten = _PREFIX_RE.sub("", rewritten)
    rewritten = rewritten.splitlines()[0].strip().strip("“”\"'「」")
    if not rewritten or len(rewritten) > 200:
        return question
    return rewritten
