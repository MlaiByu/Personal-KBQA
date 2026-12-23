import hashlib
import re
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from ..config import settings
from ..schemas import (
    DeleteResult,
    DocumentChunk,
    DocumentInfo,
    DocumentPreview,
    IngestRequest,
    IngestResult,
    ModuleAssignment,
    ModuleAssignmentResult,
    NoteRequest,
    NoteResult,
    UploadResult,
)
from ..services import keyword, modules, store
from ..services.ingest import (
    SUPPORTED_SUFFIXES,
    find_duplicate_by_hash,
    forget_source,
    ingest,
    resolve_source,
)
from ..services.retriever import rebuild_bm25

router = APIRouter(tags=["documents"])

_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def _unique_path(directory: Path, filename: str) -> Path:
    """同名文件自动加序号，避免覆盖已有资料。"""
    path = directory / filename
    stem, suffix = path.stem, path.suffix
    index = 2
    while path.exists():
        path = directory / f"{stem} ({index}){suffix}"
        index += 1
    return path


@router.get("/documents", response_model=list[DocumentInfo])
def documents() -> list[DocumentInfo]:
    _, _, metadatas = store.fetched_all()
    grouped: dict[str, dict] = {}
    for meta in metadatas:
        meta = meta or {}
        source = meta.get("source")
        if not source:
            continue
        # 纠错块用于回答加权，不属于普通资料，不混进资料架
        if meta.get("kind") == "correction" or str(source).startswith("corrections/"):
            continue
        entry = grouped.setdefault(
            source, {"source": source, "title": meta.get("title"), "chunks": 0}
        )
        entry["chunks"] += 1
    assignments = modules.load_assignments()
    for entry in grouped.values():
        entry["module"] = (
            assignments.get(entry["source"])
            or modules.classify(entry["title"], entry["source"])
        )
    return [DocumentInfo(**info) for info in sorted(grouped.values(), key=lambda x: x["source"])]


@router.get("/documents/preview", response_model=DocumentPreview)
def preview_document(
    source: str = Query(min_length=1),
    limit: int = Query(default=40, ge=1, le=200),
) -> DocumentPreview:
    """返回一份资料的分段内容，供资料架预览。"""
    documents, metadatas = store.get_by_source(source)
    items: list[DocumentChunk] = []
    title: str | None = None
    for text, meta in zip(documents, metadatas):
        meta = meta or {}
        if meta.get("source") != source:
            continue
        title = title or meta.get("title")
        items.append(
            DocumentChunk(
                chunk_index=int(meta.get("chunk_index") or 0),
                text=text or "",
                section=str(meta.get("section") or ""),
            )
        )
    if not items:
        raise HTTPException(404, "索引中没有这份资料")
    items.sort(key=lambda item: item.chunk_index)
    assignments = modules.load_assignments()
    assigned = assignments.get(source)
    return DocumentPreview(
        source=source,
        title=title,
        chunks=len(items),
        module=assigned or modules.classify(title, source),
        module_auto=not bool(assigned),
        items=items[:limit],
    )


@router.put("/documents/module", response_model=ModuleAssignmentResult)
def update_document_module(req: ModuleAssignment) -> ModuleAssignmentResult:
    """手动指定模块；module 传空表示恢复自动归类。"""
    documents, metadatas = store.get_by_source(req.source)
    if not documents:
        raise HTTPException(404, "索引中没有这份资料")
    title = next(
        (meta.get("title") for meta in metadatas if meta and meta.get("title")),
        None,
    )
    try:
        effective = modules.assign(req.source, req.module, title)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    return ModuleAssignmentResult(
        source=req.source,
        module=effective,
        module_auto=not bool((req.module or "").strip()),
    )


@router.post("/ingest", response_model=IngestResult)
def ingest_documents(req: IngestRequest | None = None) -> IngestResult:
    req = req or IngestRequest()
    try:
        return ingest(req.paths, rebuild=req.rebuild)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/notes", response_model=NoteResult)
def save_note(req: NoteRequest) -> NoteResult:
    """把回答沉淀成笔记，写入 data/docs/notes 并立即入库。"""
    title = _UNSAFE_NAME.sub("_", req.title.strip()).strip(" .")
    if title.lower().endswith(".md"):
        title = title[:-3].strip(" .")
    if not title:
        raise HTTPException(400, "笔记标题不能为空")
    title = title[:80]

    notes_dir = settings.DOCS_DIR / "notes"

    def write() -> Path:
        notes_dir.mkdir(parents=True, exist_ok=True)
        target = _unique_path(notes_dir, title + ".md")
        content = req.content
        if not content.lstrip().startswith("# "):
            content = f"# {title}\n\n{content}"
        target.write_text(content, encoding="utf-8")
        return target

    try:
        target = write()
    except OSError as e:
        raise HTTPException(500, f"写入笔记失败：{e}") from e

    rel = target.resolve().relative_to(settings.DOCS_DIR.resolve()).as_posix()
    result = ingest([rel], False, True)
    if not result.files:
        detail = "；".join(result.details) or "笔记未能入库"
        raise HTTPException(500, f"笔记已保存但入库失败：{detail}")
    return NoteResult(ok=True, source=rel, title=title, ingest=result)


@router.post("/documents/upload", response_model=UploadResult)
async def upload_document(file: UploadFile = File(...)) -> UploadResult:
    raw_name = Path((file.filename or "").replace("\\", "/")).name
    safe_name = _UNSAFE_NAME.sub("_", raw_name).strip(" .")
    if not safe_name:
        raise HTTPException(400, "文件名无效")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        allowed = "、".join(sorted(SUPPORTED_SUFFIXES))
        raise HTTPException(400, f"不支持的文件类型，仅支持：{allowed}")
    if len(safe_name) > 120:
        safe_name = safe_name[:100] + suffix

    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(limit + 1)
    if not data:
        raise HTTPException(400, "文件内容为空")
    if len(data) > limit:
        raise HTTPException(413, f"文件超过 {settings.MAX_UPLOAD_MB} MB 上限")

    digest = hashlib.sha256(data).hexdigest()
    duplicate = await run_in_threadpool(find_duplicate_by_hash, digest)
    if duplicate:
        message = f"内容与《{duplicate['title']}》相同，已跳过"
        result = IngestResult(
            files=0,
            chunks=0,
            skipped=1,
            total_chunks=store.count_cached(),
            took_ms=0.0,
            details=[message],
        )
        print(f"[upload] {safe_name}：{message}")
        return UploadResult(
            source=duplicate["source"],
            size=len(data),
            ingest=result,
            duplicate=True,
            message=message,
        )

    upload_dir = settings.DOCS_DIR / "uploads"

    def save() -> Path:
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = _unique_path(upload_dir, safe_name)
        target.write_bytes(data)
        return target

    target = await run_in_threadpool(save)
    rel = target.resolve().relative_to(settings.DOCS_DIR.resolve()).as_posix()
    # 批量上传时不在每个文件后重建 BM25，首次检索时统一重建一次
    result = await run_in_threadpool(ingest, [rel], False, True)
    if result.files:
        print(f"[upload] {rel}：{result.chunks} 块")
    else:
        print(f"[warn] 上传未入库 {rel}：{'；'.join(result.details)}")
    return UploadResult(source=rel, size=len(data), ingest=result)


@router.delete("/documents", response_model=DeleteResult)
def delete_document(
    source: str = Query(min_length=1),
    remove_file: bool = True,
) -> DeleteResult:
    try:
        path = resolve_source(source)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    docs_root = settings.DOCS_DIR.resolve()
    rel = path.relative_to(docs_root).as_posix()
    deleted_chunks = store.delete_by_source(rel)
    # 与入库时的双写对称：向量库删了，关键词索引也要删
    if keyword.enabled():
        keyword.delete_by_source(rel)
    forget_source(rel)
    modules.forget(rel)
    rebuild_bm25()

    file_deleted = False
    if remove_file and path.is_file():
        path.unlink()
        file_deleted = True

    return DeleteResult(source=rel, deleted_chunks=deleted_chunks, file_deleted=file_deleted)
