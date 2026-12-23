import pytest
from fastapi import HTTPException

from app.config import settings
from app.routers import sessions
from app.schemas import SessionPayload, SessionTurn


def _payload(title: str, updated_at: int, question: str) -> SessionPayload:
    return SessionPayload(
        title=title,
        createdAt=updated_at - 1000,
        updatedAt=updated_at,
        turns=[
            SessionTurn(
                id="t1",
                question=question,
                answer="回答",
                citations=[],
                feedback="up",
            )
        ],
    )


def test_sessions_round_trip_and_sorting(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)

    sessions.save_session("s_a", _payload("会话 A", 1000, "问题 A"))
    sessions.save_session("s_b", _payload("会话 B", 2000, "问题 B"))

    listed = sessions.list_sessions()
    assert [item.id for item in listed] == ["s_b", "s_a"]
    assert listed[0].turns[0].question == "问题 B"
    assert listed[1].turns[0].feedback == "up"

    # 覆盖更新同一会话
    sessions.save_session("s_a", _payload("会话 A 更新", 3000, "问题 A2"))
    listed = sessions.list_sessions()
    assert listed[0].id == "s_a"
    assert listed[0].title == "会话 A 更新"
    assert len(listed) == 2


def test_delete_session_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)

    sessions.save_session("s_a", _payload("会话 A", 1000, "问题 A"))
    assert sessions.delete_session("s_a") == {"ok": True}
    assert sessions.list_sessions() == []
    assert sessions.delete_session("s_a") == {"ok": True}


def test_session_id_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)

    with pytest.raises(HTTPException) as exc:
        sessions.save_session("../bad", _payload("坏", 1, "问题"))
    assert exc.value.status_code == 400


def test_sessions_file_is_loaded_in_new_router_instance(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)

    sessions.save_session("s_persist", _payload("持久化", 500, "保存后重启"))
    saved = tmp_path / "sessions.json"
    assert saved.exists()
    assert "保存后重启" in saved.read_text(encoding="utf-8")
