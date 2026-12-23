import pytest

from app.config import settings
from app.services.ingest import (
    _decode,
    _load_manifest,
    _manifest_signature,
    _save_manifest,
    chunk_document,
    chunk_text,
    extract_title,
    find_duplicate_by_hash,
    resolve_source,
    split_markdown_sections,
)


def test_decode_utf8_and_gb18030():
    text = "中文内容"
    assert _decode(text.encode("utf-8")) == text
    assert _decode(text.encode("gb18030")) == text


def test_extract_title_prefers_markdown_heading(tmp_path):
    path = tmp_path / "note.md"
    assert extract_title("# 标题\n\n正文", path) == "标题"


def test_extract_title_falls_back_to_first_line(tmp_path):
    path = tmp_path / "plain.txt"
    assert extract_title("第一行\n第二行", path) == "第一行"


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n\n ") == []


def test_chunk_text_respects_size_and_overlap(monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 30)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 8)
    text = "A" * 20 + "\n\n" + "B" * 20 + "\n\n" + "C" * 20

    chunks = chunk_text(text)

    assert len(chunks) == 3
    assert all(len(chunk) <= 30 for chunk in chunks)
    assert chunks[0][-8:] == chunks[1][:8]
    assert chunks[1][-8:] == chunks[2][:8]


def test_chunk_text_hard_splits_long_text(monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 30)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 0)

    chunks = chunk_text("字" * 100)

    assert all(len(chunk) <= 30 for chunk in chunks)
    assert sum(len(chunk) for chunk in chunks) == 100


def test_chunk_text_keeps_overlap_for_large_paragraphs(monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 400)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 80)

    chunks = chunk_text("A" * 350 + "\n\n" + "B" * 350)

    assert len(chunks) >= 2
    assert all(len(chunk) <= 400 for chunk in chunks)
    assert chunks[0][-80:] == chunks[1][:80]


def test_split_markdown_sections_tracks_paths():
    text = (
        "# 文档\n\n引言\n\n"
        "## 第一节\n\n内容一\n\n"
        "### 小节\n\n内容二\n\n"
        "## 第二节\n\n内容三"
    )

    paths = [path for path, _ in split_markdown_sections(text)]

    assert "文档" in paths
    assert "文档 > 第一节" in paths
    assert "文档 > 第一节 > 小节" in paths
    assert "文档 > 第二节" in paths


def test_split_markdown_sections_ignores_headings_in_fence():
    text = (
        "# 文档\n\n"
        "## 流程图\n\n"
        "```mermaid\n"
        "# 图内注释\n"
        "flowchart TD\n"
        "    A --> B\n"
        "```\n\n"
        "图后说明。\n\n"
        "## 下一节\n\n"
        "下一节内容"
    )

    sections = split_markdown_sections(text)

    assert [path for path, _ in sections] == ["文档", "文档 > 流程图", "文档 > 下一节"]
    body = dict(sections)["文档 > 流程图"]
    assert "# 图内注释" in body
    assert "flowchart TD" in body
    assert "图后说明。" in body


def test_chunk_text_keeps_fenced_block_whole(monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 60)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 12)
    mermaid = (
        "```mermaid\n"
        "flowchart TD\n"
        "\n"
        '    A["原始文档"] --> B["切块"]\n'
        '    B --> C["向量化"]\n'
        "\n"
        "```"
    )
    text = "前文说明可以再长一点前文说明可以再长一点\n\n" + mermaid + "\n\n后文说明"

    chunks = chunk_text(text)

    mermaid_chunks = [chunk for chunk in chunks if "```mermaid" in chunk]
    assert len(mermaid_chunks) == 1
    assert mermaid_chunks[0] == mermaid
    assert all("flowchart" not in chunk for chunk in chunks if chunk != mermaid)


def test_chunk_text_does_not_add_code_tail_to_next_chunk(monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 60)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 12)
    mermaid = "```mermaid\nflowchart TD\n    A --> B\n```"

    chunks = chunk_text(mermaid + "\n\n后文说明")

    assert chunks == [mermaid, "后文说明"]


def test_chunk_document_keeps_mermaid_whole_with_section(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 100)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 20)
    mermaid = (
        "```mermaid\n"
        "flowchart TB\n"
        '    A["加载文档"] --> B["切块"]\n'
        '    B --> C["向量化"]\n'
        "```"
    )
    text = "# 流程\n\n## 完整流程\n\n图前说明。\n\n" + mermaid + "\n\n图后说明。"

    chunks = chunk_document(text, tmp_path / "flow.md")

    mermaid_chunks = [chunk for chunk in chunks if "```mermaid" in chunk["text"]]
    assert len(mermaid_chunks) == 1
    assert mermaid_chunks[0]["text"] == mermaid
    assert mermaid_chunks[0]["section"] == "流程 > 完整流程"
    assert all("flowchart" not in chunk["text"] for chunk in chunks if chunk is not mermaid_chunks[0])


def test_chunk_document_uses_markdown_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 400)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 80)
    text = "# 文档\n\n## 租户隔离\n\n使用 do_orm_execute 注入 tenant_id。"

    chunks = chunk_document(text, tmp_path / "a.md")

    sections = {chunk["section"] for chunk in chunks}
    assert "文档" not in sections
    assert "文档 > 租户隔离" in sections
    assert any("do_orm_execute" in chunk["text"] for chunk in chunks)


def test_chunk_document_skips_heading_only_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 400)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 80)
    text = "# 文档\n\n## 第一节\n\n正文内容。\n\n## 第二节\n\n第二节正文。"

    chunks = chunk_document(text, tmp_path / "a.md")

    texts = [chunk["text"] for chunk in chunks]
    assert texts == ["## 第一节\n\n正文内容。", "## 第二节\n\n第二节正文。"]
    assert all(not chunk["text"].strip().startswith("# 文档") for chunk in chunks)


def test_chunk_document_plain_text_has_empty_section(tmp_path):
    chunks = chunk_document("普通文本", tmp_path / "a.txt")
    assert chunks == [{"text": "普通文本", "section": ""}]


def test_resolve_source_blocks_traversal(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "safe.md").write_text("safe", encoding="utf-8")
    monkeypatch.setattr(settings, "DOCS_DIR", docs)

    assert resolve_source("safe.md") == (docs / "safe.md").resolve()
    with pytest.raises(ValueError):
        resolve_source("../outside.md")


def test_manifest_round_trip_and_signature_invalidation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHROMA_DIR", tmp_path)
    monkeypatch.setattr(settings, "CHUNK_SIZE", 400)

    manifest = _load_manifest(rebuild=True)
    assert manifest["files"] == {}

    manifest["files"]["a.md"] = {"sha256": "abc", "size": 3, "chunks": 1}
    _save_manifest(manifest)
    assert _load_manifest()["files"]["a.md"]["sha256"] == "abc"

    monkeypatch.setattr(settings, "CHUNK_SIZE", 300)
    assert _load_manifest()["files"] == {}


def test_manifest_signature_contains_key_settings(monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 123)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 45)

    signature = _manifest_signature()

    assert signature["chunk_size"] == 123
    assert signature["chunk_overlap"] == 45
    assert signature["chunker"] == "markdown-sections-v4"
    assert "embedding_model" in signature


def test_find_duplicate_by_hash_uses_manifest_title(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHROMA_DIR", tmp_path)
    manifest = _load_manifest(rebuild=True)
    manifest["files"]["uploads/a.md"] = {
        "sha256": "abc123", "size": 10, "chunks": 1, "title": "资料 A",
    }
    _save_manifest(manifest)

    assert find_duplicate_by_hash("abc123") == {
        "source": "uploads/a.md", "title": "资料 A",
    }
    assert find_duplicate_by_hash("other") is None
    assert find_duplicate_by_hash("") is None
