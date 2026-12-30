from itertools import pairwise

import pytest

from kemai_tutor.knowledge.chunker import MarkdownChunker


def test_chunker_preserves_heading_paths_and_source_positions() -> None:
    text = "# 课程\n前言内容。\n## 列表\n列表可以修改。\n## 元组\n元组创建后不能修改。"

    chunks = MarkdownChunker(max_chars=80, overlap=10).chunk("doc-1", text)

    assert [chunk.heading_path for chunk in chunks] == [
        ("课程",),
        ("课程", "列表"),
        ("课程", "元组"),
    ]
    assert all(text[chunk.start_char : chunk.end_char].strip() == chunk.content for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == ["doc-1:0000", "doc-1:0001", "doc-1:0002"]


def test_chunker_splits_long_section_with_bounded_overlap() -> None:
    body = "课程内容" * 30
    text = f"# 长章节\n{body}"

    chunks = MarkdownChunker(max_chars=40, overlap=10).chunk("doc-2", text)

    assert len(chunks) > 3
    assert all(len(chunk.content) <= 40 for chunk in chunks)
    assert all(left.start_char < right.start_char for left, right in pairwise(chunks))
    assert all(left.end_char > right.start_char for left, right in pairwise(chunks))
    assert all(chunk.heading_path == ("长章节",) for chunk in chunks)


def test_chunker_handles_empty_and_invalid_settings() -> None:
    assert MarkdownChunker().chunk("doc-empty", "  \n\n") == []

    with pytest.raises(ValueError):
        MarkdownChunker(max_chars=50, overlap=50)


def test_chunker_keeps_deeper_headings_under_parent() -> None:
    text = "# 根\n## 父\n### 子\n正文。"

    chunks = MarkdownChunker().chunk("doc-3", text)

    assert len(chunks) == 1
    assert chunks[0].heading_path == ("根", "父", "子")
