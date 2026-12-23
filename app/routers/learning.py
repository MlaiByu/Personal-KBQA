"""学习闭环接口：回答反馈、待改进列表、纠错入库。"""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..config import settings
from ..schemas import (
    CorrectionRequest,
    CorrectionResult,
    FeedbackItem,
    FeedbackListResult,
    FeedbackRequest,
    FeedbackResolveRequest,
    FeedbackResolveResult,
    FeedbackResult,
)
from ..services.ingest import ingest

router = APIRouter(tags=["learning"])

_feedback_lock = threading.Lock()
_status_lock = threading.Lock()
_STATUS_NAME = "feedback_status.json"
_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def _feedback_path() -> Path:
    return settings.DATA_DIR / "feedback.jsonl"


def _status_path() -> Path:
    return settings.DATA_DIR / _STATUS_NAME


def _slim_citations(citations: list[dict]) -> list[dict]:
    """只保存来源定位信息，不重复存片段正文。"""
    slim: list[dict] = []
    for item in citations[:20]:
        if not isinstance(item, dict):
            continue
        slim.append({
            "source": str(item.get("source") or ""),
            "title": item.get("title"),
            "chunk_index": item.get("chunk_index"),
        })
    return slim


def _append_feedback(record: dict) -> Path:
    path = _feedback_path()
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _feedback_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return path


def _read_feedback() -> list[dict]:
    path = _feedback_path()
    if not path.exists():
        return []
    records: list[dict] = []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"读取反馈失败：{e}") from e
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            records.append(item)
    return records


def _latest_by_turn(records: list[dict]) -> dict[str, dict]:
    """按 turn_id 去重，同一轮多次反馈以最后一条为准。"""
    latest: dict[str, dict] = {}
    for index, record in enumerate(records):
        key = str(record.get("turn_id") or "").strip() or f"__line_{index}"
        merged = dict(record)
        merged["turn_id"] = key
        latest[key] = merged
    return latest


def _load_status() -> dict[str, dict]:
    path = _status_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def _save_status(status: dict[str, dict]) -> None:
    path = _status_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def _mark_status(turn_id: str, status: str) -> None:
    turn_id = str(turn_id or "").strip()
    if not turn_id:
        return
    with _status_lock:
        data = _load_status()
        data[turn_id] = {
            "status": status,
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        _save_status(data)


def _correction_title(question: str) -> str:
    clean = re.sub(r"\s+", " ", question).strip()
    return f"纠错：{clean[:60]}" if clean else "纠错"


def _correction_markdown(question: str, answer: str, note: str) -> str:
    blocks = [
        f"# {_correction_title(question)}",
        "## 问题",
        question.strip(),
        "## 标准答案",
        answer.strip(),
        "## 备注",
        note.strip() or "无",
    ]
    return "\n\n".join(blocks) + "\n"


def write_correction_file(question: str, answer: str, note: str = "") -> Path:
    """按固定格式写入 data/docs/corrections/<id>.md，返回绝对路径。"""
    directory = settings.DOCS_DIR / "corrections"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = _UNSAFE_NAME.sub("_", question.strip()).strip(" .")[:30].strip(" .") or "修正"
    filename = f"{stamp}-{safe}-{uuid.uuid4().hex[:4]}.md"
    path = directory / filename
    path.write_text(_correction_markdown(question, answer, note), encoding="utf-8")
    return path


@router.post("/feedback", response_model=FeedbackResult)
def save_feedback(req: FeedbackRequest) -> FeedbackResult:
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "turn_id": req.turn_id,
        "session_id": req.session_id,
        "verdict": req.verdict,
        "reason": req.reason.strip(),
        "question": req.question,
        "answer": req.answer[:4000],
        "standalone_query": req.standalone_query,
        "citations": _slim_citations(req.citations),
        "model": req.model,
    }
    try:
        path = _append_feedback(record)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"保存反馈失败：{e}") from e
    return FeedbackResult(ok=True, file=path.name)


@router.get("/feedback", response_model=FeedbackListResult)
def list_feedback() -> FeedbackListResult:
    """只返回最新状态为点踩、且尚未处理（已解决/忽略）的记录。"""
    latest = _latest_by_turn(_read_feedback())
    status = _load_status()
    items: list[FeedbackItem] = []
    for key, record in latest.items():
        if record.get("verdict") != "down":
            continue
        mark = status.get(key)
        if mark and str(mark.get("status") or "") in {"resolved", "ignored"}:
            continue
        items.append(FeedbackItem(
            ts=str(record.get("ts") or ""),
            turn_id=key,
            session_id=str(record.get("session_id") or ""),
            verdict="down",
            reason=str(record.get("reason") or ""),
            question=str(record.get("question") or ""),
            answer=str(record.get("answer") or ""),
            standalone_query=str(record.get("standalone_query") or ""),
            citations=record.get("citations") if isinstance(record.get("citations"), list) else [],
            model=str(record.get("model") or ""),
        ))
    items.sort(key=lambda item: item.ts, reverse=True)
    return FeedbackListResult(items=items, total=len(items))


@router.post("/feedback/resolve", response_model=FeedbackResolveResult)
def resolve_feedback(req: FeedbackResolveRequest) -> FeedbackResolveResult:
    try:
        _mark_status(req.turn_id, req.status)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"保存处理状态失败：{e}") from e
    return FeedbackResolveResult(ok=True, turn_id=req.turn_id, status=req.status)


@router.post("/corrections", response_model=CorrectionResult)
def write_correction(req: CorrectionRequest) -> CorrectionResult:
    """把一条纠错写成 Markdown 放进资料库，并立即入库。"""
    try:
        path = write_correction_file(req.question, req.answer, req.note)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"写入纠错文件失败：{e}") from e

    docs_root = settings.DOCS_DIR.resolve()
    rel = path.resolve().relative_to(docs_root).as_posix()
    result = ingest([rel], False, True)
    failed = not result.files
    if failed:
        detail = "；".join(result.details) or "纠错未能入库"
        raise HTTPException(status_code=500, detail=f"纠错已保存但入库失败：{detail}")
    if req.turn_id:
        try:
            _mark_status(req.turn_id, "resolved")
        except OSError as e:
            print(f"[warn] 标记反馈已解决失败: {e}")
    return CorrectionResult(
        ok=True,
        source=rel,
        title=_correction_title(req.question),
        ingest=result,
    )
