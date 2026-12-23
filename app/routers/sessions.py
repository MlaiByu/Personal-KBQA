"""对话历史服务端存储：让不同浏览器看到同一份会话。"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..config import settings
from ..schemas import SessionModel, SessionPayload

router = APIRouter(tags=["sessions"])

_SESSION_ID_RE = re.compile(r"^[\w-]{1,80}$")
_lock = threading.RLock()
_FILENAME = "sessions.json"
_MAX_SESSIONS = 100


def _file() -> Path:
    return settings.DATA_DIR / _FILENAME


def _load() -> dict[str, dict]:
    path = _file()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[warn] 读取 {path.name} 失败：{e}")
        return {}
    items = raw.get("sessions") if isinstance(raw, dict) else None
    if not isinstance(items, dict):
        return {}
    return {str(key): value for key, value in items.items() if isinstance(value, dict)}


def _write(sessions: dict[str, dict]) -> None:
    path = _file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"sessions": sessions}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


@router.get("/sessions", response_model=list[SessionModel])
def list_sessions() -> list[SessionModel]:
    with _lock:
        items = list(_load().values())
    result: list[SessionModel] = []
    for item in items:
        try:
            result.append(SessionModel(**item))
        except Exception:
            continue
    result.sort(key=lambda s: s.updatedAt, reverse=True)
    return result


@router.put("/sessions/{session_id}", response_model=SessionModel)
def save_session(session_id: str, payload: SessionPayload) -> SessionModel:
    if not _SESSION_ID_RE.match(session_id):
        raise HTTPException(status_code=400, detail="会话 ID 无效")
    record = SessionModel(id=session_id, **payload.model_dump())
    with _lock:
        sessions = _load()
        sessions[session_id] = record.model_dump()
        if len(sessions) > _MAX_SESSIONS:
            ordered = sorted(
                sessions.values(),
                key=lambda item: int(item.get("updatedAt") or 0),
                reverse=True,
            )
            sessions = {item["id"]: item for item in ordered[:_MAX_SESSIONS]}
        try:
            _write(sessions)
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"保存对话历史失败：{e}") from e
    return record


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    if not _SESSION_ID_RE.match(session_id):
        raise HTTPException(status_code=400, detail="会话 ID 无效")
    with _lock:
        sessions = _load()
        if session_id in sessions:
            sessions.pop(session_id)
            try:
                _write(sessions)
            except OSError as e:
                raise HTTPException(status_code=500, detail=f"删除对话历史失败：{e}") from e
    return {"ok": True}
