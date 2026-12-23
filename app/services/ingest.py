"""文档入库：读取 data/docs 下的文件，切块、向量化并写入 Chroma。"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from ..config import settings
from ..schemas import IngestResult
from . import keyword, store
from .embedding import embed_texts
from .retriever import mark_bm25_dirty, rebuild_bm25

_TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
SUPPORTED_SUFFIXES = _TEXT_SUFFIXES | {".pdf", ".docx"}


# ---------------------------------------------------------------- 文本读取

def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean_extracted_text(text: str) -> str:
    """清理 PDF 常见的断裂换行：中文行内换行直接拼接，英文断词去掉连字符。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=[A-Za-z0-9])-\n(?=[A-Za-z0-9])", "", text)
    text = re.sub(r"(?<=[一-鿿])\n(?=[一-鿿])", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("读取 PDF 需要安装 pypdf：pip install pypdf") from e

    try:
        reader = PdfReader(str(path))
    except Exception as e:
        raise RuntimeError(f"无法打开 PDF：{e}") from e

    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):
                raise RuntimeError("PDF 已加密，需要密码才能读取")
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError("PDF 已加密，无法读取") from e

    pages: list[str] = []
    failed = 0
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            failed += 1
            continue
        text = _clean_extracted_text(text)
        if text:
            pages.append(text)

    if not pages:
        reason = "页面提取失败" if failed else "可能是扫描件，需要先做 OCR"
        raise RuntimeError(f"PDF 中没有可提取的文本（{reason}）")

    if failed:
        print(f"[warn] {path.name}: {failed} 页提取失败，已跳过")

    return "\n\n".join(pages)


def _load_docx(path: Path) -> str:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as e:
        raise RuntimeError("读取 DOCX 需要安装 python-docx：pip install python-docx") from e

    try:
        document = docx.Document(str(path))
    except Exception as e:
        raise RuntimeError(f"无法打开 DOCX：{e}") from e

    blocks: list[str] = []
    # 按正文顺序遍历，段落和表格都保留
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style is not None else ""
            if style.startswith("Heading"):
                match = re.search(r"(\d+)", style)
                level = min(int(match.group(1)) if match else 2, 6)
                text = f"{'#' * level} {text}"
            blocks.append(text)
        elif tag == "tbl":
            table = Table(child, document)
            rows = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append("\n".join(rows))

    if not blocks:
        raise RuntimeError("DOCX 中没有可提取的文本")
    return "\n\n".join(blocks)


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _TEXT_SUFFIXES:
        return _decode(path.read_bytes())
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    raise RuntimeError(f"不支持的文件类型：{suffix}")


def extract_title(text: str, path: Path) -> str:
    if path.suffix.lower() in {".md", ".markdown"}:
        m = re.search(r"^#{1,6}\s+(.+)$", text, re.MULTILINE)
        if m:
            return m.group(1).strip()[:120]
    for line in text.splitlines():
        line = re.sub(r"^#{1,6}\s+", "", line.strip())
        if line:
            return line[:80]
    return path.stem


# ---------------------------------------------------------------- 切块

def _chunk_params() -> tuple[int, int]:
    """返回实际使用块大小和重叠；重叠必须小于块大小。"""
    size = max(1, settings.CHUNK_SIZE)
    overlap = max(0, min(settings.CHUNK_OVERLAP, size - 1))
    return size, overlap


_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _fence_start(line: str) -> str:
    """识别围栏代码块的起始标记，返回 ``` 或 ~~~ 形式的标记串。"""
    match = _FENCE_RE.match(line)
    return match.group(1) if match else ""


def _is_fence_end(line: str, fence: str) -> bool:
    """判断一行是否闭合当前围栏：同种符号、长度不短于起始、行内没有其它文字。"""
    match = _FENCE_RE.match(line)
    if not match:
        return False
    marker = match.group(1)
    return (
        marker[0] == fence[0]
        and len(marker) >= len(fence)
        and not line.strip().strip("`~").strip()
    )


def _split_blocks(text: str) -> list[str]:
    """按空行分段，但围栏代码块内部的空行不拆，整块原样保留。"""
    blocks: list[str] = []
    lines: list[str] = []
    fence = ""

    def flush() -> None:
        block = "\n".join(lines).strip()
        if block:
            blocks.append(block)
        lines.clear()

    for line in text.splitlines():
        if fence:
            lines.append(line)
            if _is_fence_end(line, fence):
                fence = ""
            continue
        start = _fence_start(line)
        if start:
            if lines:
                flush()
            fence = start
            lines.append(line)
            continue
        if not line.strip():
            flush()
            continue
        lines.append(line)
    flush()
    return blocks


def _split_units(text: str) -> list[str]:
    """先按段落切，过长的段再按句子切，仍过长的硬切。

    每个单元最多 size-overlap-2 个字符，保证打包时还能放下重叠部分，
    否则长段落会挤掉重叠，造成切块之间没有重合。
    围栏代码块（如 mermaid 流程图）整块作为一个单元，不拆段也不按句子切。
    """
    size, overlap = _chunk_params()
    cap = max(1, size - overlap - 2)
    units: list[str] = []
    for para in _split_blocks(text):
        if _fence_start(para):
            units.append(para)
            continue
        if len(para) <= cap:
            units.append(para)
            continue
        for sentence in re.split(r"(?<=[。！？!?；;])", para):
            sentence = sentence.strip()
            if not sentence:
                continue
            while len(sentence) > cap:
                units.append(sentence[:cap])
                sentence = sentence[cap:]
            if sentence:
                units.append(sentence)
    return units


def chunk_text(text: str) -> list[str]:
    """按 CHUNK_SIZE 打包，相邻块保留 CHUNK_OVERLAP 字符重叠。

    围栏代码块整块独立成块：不与前后文字合并，也不把尾部的代码碎片带到下一块。
    """
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    size, overlap = _chunk_params()
    chunks: list[str] = []
    current = ""
    for unit in _split_units(text):
        if _fence_start(unit):
            if current:
                chunks.append(current)
                current = ""
            chunks.append(unit)
            continue
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= size:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            if not tail or len(tail) + 2 + len(unit) > size:
                current = unit
            else:
                current = f"{tail}\n\n{unit}"
    if current.strip():
        chunks.append(current)
    return chunks


_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+")


def _is_heading_only(text: str) -> bool:
    """判断一块是否只有标题行、没有任何正文。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_HEADING_LINE_RE.match(line) for line in lines)


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题分节，返回（标题层级路径，正文）。

    围栏代码块内部的行不参与标题识别，避免图里的 `#` 注释被切成新章节。
    """
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    fence = ""

    def flush() -> None:
        if not body:
            return
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(title for _, title in stack), content))
        body.clear()

    for line in text.splitlines():
        if fence:
            body.append(line)
            if _is_fence_end(line, fence):
                fence = ""
            continue
        start = _fence_start(line)
        if start:
            fence = start
            body.append(line)
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            flush()
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2).strip()))
        body.append(line)
    flush()
    return sections


def chunk_document(text: str, path: Path) -> list[dict]:
    """切块：Markdown 按标题分节，其他格式按段落切。

    返回的每项包含 text（原文）和 section（标题层级路径，用于向量化上下文）。
    """
    if path.suffix.lower() not in {".md", ".markdown"}:
        return [{"text": chunk, "section": ""} for chunk in chunk_text(text)]

    chunks: list[dict] = []
    for section, body in split_markdown_sections(text):
        for chunk in chunk_text(body):
            # 只有标题、没有正文的块检索价值为零，还会占掉 top_k 名额
            if _is_heading_only(chunk):
                continue
            chunks.append({"text": chunk, "section": section})
    return chunks


# ---------------------------------------------------------------- 入库

def list_documents() -> list[Path]:
    if not settings.DOCS_DIR.exists():
        return []
    return sorted(
        p for p in settings.DOCS_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def resolve_source(source: str) -> Path:
    """把来源路径解析成 docs 目录内的绝对路径，越界时抛出 ValueError。"""
    docs_root = settings.DOCS_DIR.resolve()
    candidate = (docs_root / source).resolve()
    if not candidate.is_relative_to(docs_root):
        raise ValueError(f"路径越界：{source}")
    return candidate


def _resolve_requested(paths: list[str]) -> list[Path]:
    """把请求里的相对路径解析成 docs 目录内真实文件，阻止目录穿越。"""
    resolved: list[Path] = []
    for raw in paths:
        candidate = resolve_source(raw)
        if candidate.is_file():
            resolved.append(candidate)
        elif candidate.is_dir():
            resolved.extend(
                p for p in sorted(candidate.rglob("*"))
                if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            )
        else:
            raise ValueError(f"文件不存在：{raw}")
    return resolved


# ---------------------------------------------------------------- 入库清单

_MANIFEST_NAME = "ingest_manifest.json"
_MANIFEST_VERSION = 1


def _manifest_path() -> Path:
    return settings.CHROMA_DIR / _MANIFEST_NAME


def _manifest_signature() -> dict:
    """切块或向量化配置变化时，旧清单自动失效。"""
    return {
        "collection": settings.CHROMA_COLLECTION,
        "embedding_model": settings.EMBEDDING_MODEL,
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "chunker": "markdown-sections-v4",
    }


def _load_manifest(rebuild: bool = False) -> dict:
    signature = _manifest_signature()
    empty = {"version": _MANIFEST_VERSION, **signature, "files": {}}
    if rebuild:
        return empty
    try:
        data = json.loads(_manifest_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        return empty
    for key, value in signature.items():
        if data.get(key) != value:
            return empty
    data["version"] = _MANIFEST_VERSION
    return data


def _save_manifest(manifest: dict) -> None:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def _clear_manifest() -> None:
    try:
        _manifest_path().unlink()
    except OSError:
        pass


def forget_source(source: str) -> None:
    """删除文档后同步移除清单记录，否则同名文件重新上传会被当成未变化跳过。"""
    manifest = _load_manifest()
    if manifest["files"].pop(source, None) is not None:
        try:
            _save_manifest(manifest)
        except Exception as e:
            print(f"[warn] 更新入库清单失败: {e}")


def _lookup_title(source: str) -> str:
    """从索引或原始文件里补取标题，兼容旧清单没有 title 字段的情况。"""
    try:
        _, metadatas = store.get_by_source(source)
        for meta in metadatas:
            if meta and meta.get("title"):
                return str(meta["title"])
    except Exception:
        pass
    try:
        path = resolve_source(source)
        if path.is_file():
            return extract_title(load_text(path), path)
    except Exception:
        pass
    return Path(source).stem


def find_duplicate_by_hash(digest: str) -> dict | None:
    """按文件内容 sha256 查找已入库资料，返回 {source, title} 或 None。"""
    if not digest:
        return None
    manifest = _load_manifest()
    for source, entry in manifest["files"].items():
        if not isinstance(entry, dict) or entry.get("sha256") != digest:
            continue
        title = entry.get("title") or _lookup_title(source)
        return {"source": source, "title": title or Path(source).stem}
    return None


def ingest(
    paths: list[str] | None = None,
    rebuild: bool = False,
    defer_bm25: bool = False,
) -> IngestResult:
    started = time.perf_counter()
    settings.DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if rebuild:
        store.reset_collection()
        if keyword.enabled():
            keyword.reset()
        _clear_manifest()

    manifest = _load_manifest(rebuild)
    files_manifest = manifest["files"]

    files = _resolve_requested(paths) if paths else list_documents()
    docs_root = settings.DOCS_DIR.resolve()

    file_count = chunk_count = skipped = 0
    details: list[str] = []

    for path in files:
        source = path.resolve().relative_to(docs_root).as_posix()
        try:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            entry = files_manifest.get(source)
            if entry and entry.get("sha256") == digest:
                skipped += 1
                details.append(f"跳过（未变化）：{source}")
                continue

            text = load_text(path)
            chunk_items = chunk_document(text, path)
            if not chunk_items:
                skipped += 1
                details.append(f"跳过（空文件）：{source}")
                continue

            title = extract_title(text, path)
            chunks = [item["text"] for item in chunk_items]
            # 章节标题只用于向量化，Chroma 里仍存原始片段
            embed_inputs = [
                f"{item['section']}\n{item['text']}" if item["section"] else item["text"]
                for item in chunk_items
            ]

            # 先完成向量化，再替换旧块；编码失败时原有索引仍然可用
            vectors = embed_texts(embed_inputs)
            ids = [
                hashlib.sha1(f"{source}:{i}".encode()).hexdigest()[:24]
                for i in range(len(chunks))
            ]
            kind = "correction" if source.startswith("corrections/") else "document"
            metadatas = [
                {
                    "source": source,
                    "title": title,
                    "chunk_index": i,
                    "section": item["section"],
                    "kind": kind,
                }
                for i, item in enumerate(chunk_items)
            ]
            store.delete_by_source(source)
            store.upsert_chunks(ids, chunks, vectors, metadatas)
            # 关键词索引与向量库双写，保证两路召回看到同一批片段
            if keyword.enabled():
                keyword.delete_by_source(source)
                keyword.index_chunks(ids, chunks, metadatas)

            files_manifest[source] = {
                "sha256": digest,
                "size": len(raw),
                "chunks": len(chunks),
                "title": title,
            }
            file_count += 1
            chunk_count += len(chunks)
            details.append(f"已入库：{source}（{len(chunks)} 块）")
        except Exception as e:
            skipped += 1
            details.append(f"失败：{source} — {e}")

    try:
        _save_manifest(manifest)
    except Exception as e:
        print(f"[warn] 保存入库清单失败: {e}")

    if defer_bm25:
        mark_bm25_dirty()
    else:
        rebuild_bm25()

    return IngestResult(
        files=file_count,
        chunks=chunk_count,
        skipped=skipped,
        total_chunks=store.count(),
        took_ms=round((time.perf_counter() - started) * 1000, 1),
        details=details,
    )


# ---------------------------------------------------------------- CLI

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="把 data/docs 下的文档导入知识库")
    parser.add_argument("paths", nargs="*", help="相对 data/docs 的路径；缺省为整个目录")
    parser.add_argument("--rebuild", action="store_true", help="清空索引后全量重建")
    args = parser.parse_args()

    result = ingest(args.paths or None, rebuild=args.rebuild)
    print(f"文件 {result.files} 个，新增 {result.chunks} 块，跳过 {result.skipped} 个，"
          f"库内共 {result.total_chunks} 块，耗时 {result.took_ms} ms")
    for line in result.details:
        print("  " + line)


if __name__ == "__main__":
    main()
