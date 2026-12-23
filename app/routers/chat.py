import json
import re
import time
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from ..schemas import ChatRequest, ChatResponse, SearchHit
from ..services import conversation, llm
from ..services.retriever import retrieve, retrieve_near_misses

router = APIRouter(tags=["chat"])

NO_RESULT_ANSWER = (
    "知识库中没有找到相关内容。"
    "可以先把补充资料添加到资料架，或者换一种问法再试。"
)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


_CITE_RE = re.compile(r"\[(\d+)\]")


def _sanitize_citations(text: str, max_index: int) -> str:
    """去掉超出引用范围的 [n]，避免产生点不开的来源编号。"""
    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return match.group(0) if 1 <= index <= max_index else ""

    return _CITE_RE.sub(replace, text)


def _append_citation_hint(answer: str, hits: list[dict]) -> str:
    if not hits or not answer or _CITE_RE.search(answer):
        return answer
    if "没有找到相关内容" in answer:
        return answer
    return answer + "\n\n（提示：本次回答未标注引用，请结合下方来源核对。）"


def _context_chars(hits: list[dict]) -> int:
    return sum(len(str(hit.get("text") or "")) for hit in hits)


def _extractive_answer(hits: list[dict]) -> str:
    """未配置或调用大模型失败时，直接把检索片段按 [1][2] 拼成回答。"""
    lines = [
        "当前为仅检索模式（未调用大模型），下面直接摘录知识库中最相关的片段：",
        "",
    ]
    for index, hit in enumerate(hits, start=1):
        title = str(hit.get("title") or "").strip()
        if not title:
            source = str(hit.get("source") or "")
            title = Path(source).stem if source else "未命名资料"
        text = str(hit.get("text") or "").strip()
        if len(text) > 360:
            text = text[:360].rstrip() + "…"
        lines.append(f"[{index}] 《{title}》")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip()


def _build_suggestions(hits: list[dict]) -> list[str]:
    """用命中标题/章节拼 2-3 个模板追问，不额外调大模型。"""
    titles: list[str] = []
    sections: list[str] = []
    for hit in hits:
        title = str(hit.get("title") or "").strip()
        if not title:
            source = str(hit.get("source") or "")
            title = Path(source).stem if source else ""
        if title and title not in titles:
            titles.append(title)
        section = str(hit.get("section") or "").strip()
        if section:
            tail = section.split(">")[-1].strip()
            if tail and tail not in sections and tail != title and len(tail) <= 24:
                sections.append(tail)

    out: list[str] = []
    if titles:
        out.append(f"《{titles[0]}》里还讲了什么？")
    if sections:
        out.append(f"关于「{sections[0]}」，资料里还有哪些细节？")
    if len(titles) > 1 and len(out) < 3:
        out.append(f"《{titles[1]}》里还讲了什么？")
    if len(out) < 2 and len(titles) > 1:
        out.append(f"《{titles[0]}》和《{titles[1]}》有什么关系？")
    if len(out) < 2 and titles:
        out.append(f"《{titles[0]}》的关键要点有哪些？")

    unique: list[str] = []
    for text in out:
        if text not in unique:
            unique.append(text)
    return unique[:3]


def _meta_payload(
    citations: list[dict],
    hits: list[dict],
    standalone: str,
    mode: str,
    near_misses: list[dict] | None = None,
) -> dict:
    suggest = _build_suggestions(hits) if hits else []
    return {
        "citations": citations,
        "standalone_query": standalone,
        "model": llm.current_model(),
        "context_chars": _context_chars(hits) if mode == "llm" else 0,
        "context_chunks": len(hits) if mode == "llm" else 0,
        "mode": mode,
        "suggestions": suggest,
        "near_misses": near_misses or [],
    }


async def _safe_near_misses(
    query: str,
    allowed_sources: list[str] | None,
) -> list[dict]:
    try:
        return await run_in_threadpool(
            retrieve_near_misses, query, 2, allowed_sources
        )
    except Exception as e:
        print(f"[warn] 获取低分兜底片段失败: {e}")
        return []


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    started = time.perf_counter()
    history = [m.model_dump() for m in req.history]

    # 多轮追问先改写成独立问题，再检索
    standalone = await conversation.standalone_query(req.question, history)

    # 检索是 CPU 密集操作，放到线程池，避免阻塞事件循环
    hits = await run_in_threadpool(
        retrieve, standalone, req.top_k, req.use_rerank, req.sources
    )
    citations = [SearchHit(**hit) for hit in hits]

    if not hits:
        near = await _safe_near_misses(standalone, req.sources)
        return ChatResponse(
            answer=NO_RESULT_ANSWER,
            citations=[],
            near_misses=[SearchHit(**hit) for hit in near],
            took_ms=round((time.perf_counter() - started) * 1000, 1),
            standalone_query=standalone,
            model=llm.current_model(),
            context_chars=0,
            mode="no_result",
        )

    if not llm.is_configured():
        answer = _extractive_answer(hits)
        mode = "extractive"
    else:
        try:
            answer = await llm.complete(
                req.question,
                hits,
                conversation.trim_history(history),
            )
            mode = "llm"
        except llm.LLMError as e:
            print(f"[warn] 调用大模型失败，切换为仅检索模式: {e}")
            answer = _extractive_answer(hits)
            mode = "extractive"

    answer = _sanitize_citations(answer, len(hits))
    if mode == "llm":
        if not answer:
            answer = "模型返回了空回答，请稍后重试。"
        else:
            answer = _append_citation_hint(answer, hits)

    return ChatResponse(
        answer=answer,
        citations=citations,
        took_ms=round((time.perf_counter() - started) * 1000, 1),
        standalone_query=standalone,
        suggestions=_build_suggestions(hits),
        model=llm.current_model(),
        context_chars=_context_chars(hits) if mode == "llm" else 0,
        mode=mode,
    )


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE 流式问答：先发 meta（引用），再逐段发 delta，最后 done。"""
    started = time.perf_counter()
    history = [m.model_dump() for m in req.history]
    standalone = await conversation.standalone_query(req.question, history)

    hits = await run_in_threadpool(
        retrieve, standalone, req.top_k, req.use_rerank, req.sources
    )
    citations = [SearchHit(**hit).model_dump() for hit in hits]

    near_models: list[dict] = []
    if not hits:
        near = await _safe_near_misses(standalone, req.sources)
        near_models = [SearchHit(**hit).model_dump() for hit in near]

    configured = llm.is_configured()
    if not hits:
        mode = "no_result"
    elif configured:
        mode = "llm"
    else:
        mode = "extractive"
    meta = _meta_payload(citations, hits, standalone, mode, near_models)

    def took() -> float:
        return round((time.perf_counter() - started) * 1000, 1)

    async def events():
        yield _sse("meta", meta)
        if not hits:
            yield _sse("delta", {"text": NO_RESULT_ANSWER})
            yield _sse("done", {"took_ms": took()})
            return
        if not configured:
            yield _sse("delta", {"text": _extractive_answer(hits)})
            yield _sse("done", {"took_ms": took()})
            return

        emitted = False
        try:
            async for token in llm.stream_complete(
                req.question,
                hits,
                conversation.trim_history(history),
            ):
                emitted = True
                yield _sse("delta", {"text": token})
        except llm.LLMError as e:
            print(f"[warn] 流式调用大模型失败，切换为仅检索模式: {e}")
            prefix = "\n\n---\n\n" if emitted else ""
            notice = "（模型调用失败，已切换为仅检索模式）\n\n"
            yield _sse("mode", {"mode": "extractive", "model": ""})
            yield _sse("delta", {"text": prefix + notice + _extractive_answer(hits)})
        yield _sse("done", {"took_ms": took()})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
