"""资料模块归类：手动映射优先，否则按标题关键词自动归类。"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from ..config import settings

MODULE_ORDER = ["RAG", "对话与 Agent", "工程与部署", "评测与数据", "其他"]

_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "RAG",
        (
            "rag", "检索增强", "向量", "召回", "重排", "bm25", "embedding",
            "切块", "切片", "chroma", "知识库",
        ),
    ),
    (
        "对话与 Agent",
        (
            "agent", "智能体", "对话", "多轮", "记忆", "上下文", "会话",
            "提示词", "prompt", "追问",
        ),
    ),
    (
        "工程与部署",
        (
            "docker", "容器", "部署", "uvicorn", "fastapi", "端口",
            "nginx", "运维", "环境变量",
        ),
    ),
    (
        "评测与数据",
        ("评测", "指标", "mrr", "recall", "测试", "数据集", "语料", "命中率"),
    ),
]

_FILENAME = "modules.json"
_lock = threading.RLock()


def _file() -> Path:
    return settings.DATA_DIR / _FILENAME


def classify(title: str | None, source: str = "") -> str:
    """按标题关键词打分，取最高分模块；没有命中归入「其他」。"""
    text = str(title or source or "").lower()
    best = "其他"
    best_score = 0
    for name, keywords in _RULES:
        score = sum(text.count(keyword) for keyword in keywords)
        if score > best_score:
            best, best_score = name, score
    return best


def load_assignments() -> dict[str, str]:
    path = _file()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[warn] 读取 {path.name} 失败：{e}")
        return {}
    items = raw.get("assignments") if isinstance(raw, dict) else None
    if not isinstance(items, dict):
        return {}
    assignments: dict[str, str] = {}
    for source, name in items.items():
        if source and isinstance(name, str) and name.strip():
            assignments[str(source)] = name.strip()
    return assignments


def _write(assignments: dict[str, str]) -> None:
    path = _file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"assignments": assignments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def module_for(source: str, title: str | None) -> str:
    return load_assignments().get(source) or classify(title, source)


def assign(source: str, module: str | None, title: str | None = None) -> str:
    """设置模块；module 为空表示恢复自动归类，返回最终生效的模块。"""
    source = str(source or "").strip()
    if not source:
        raise ValueError("资料路径不能为空")
    name = str(module or "").strip()
    if len(name) > 40:
        raise ValueError("模块名称不能超过 40 个字符")

    with _lock:
        assignments = load_assignments()
        if name:
            assignments[source] = name
        else:
            assignments.pop(source, None)
            name = classify(title, source)
        _write(assignments)
    return name


def forget(source: str) -> None:
    """资料删除后清掉它的手动归类，避免留下脏数据。"""
    with _lock:
        assignments = load_assignments()
        if source in assignments:
            assignments.pop(source, None)
            _write(assignments)
