"""把课程文档切成保留章节与原文位置的片段。"""

import re
from dataclasses import dataclass

from kemai_tutor.knowledge.models import TextChunk

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE_BREAKS = "。！？；.!?;\n"


@dataclass(frozen=True, slots=True)
class _Section:
    heading_path: tuple[str, ...]
    start_char: int
    end_char: int


class MarkdownChunker:
    """按 Markdown 章节组织文本，再用滑动窗口处理超长章节。"""

    def __init__(
        self,
        *,
        max_chars: int = 360,
        overlap: int = 60,
        default_heading: str = "课程资料",
    ) -> None:
        if max_chars < 20:
            raise ValueError("max_chars 不能小于 20")
        if overlap < 0 or overlap >= max_chars:
            raise ValueError("overlap 必须大于等于 0 且小于 max_chars")
        self.max_chars = max_chars
        self.overlap = overlap
        self.default_heading = default_heading

    def chunk(self, document_id: str, text: str) -> list[TextChunk]:
        """返回顺序稳定、编号可重复生成的片段列表。"""

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        chunks: list[TextChunk] = []
        for section in self._sections(normalized):
            for start_char, end_char in self._windows(
                section.start_char, section.end_char, normalized
            ):
                content = normalized[start_char:end_char].strip()
                if not content:
                    continue
                chunks.append(
                    TextChunk(
                        chunk_id=f"{document_id}:{len(chunks):04d}",
                        document_id=document_id,
                        content=content,
                        heading_path=section.heading_path,
                        start_char=start_char,
                        end_char=end_char,
                    )
                )
        return chunks

    def _sections(self, text: str) -> list[_Section]:
        sections: list[_Section] = []
        heading_stack: list[tuple[int, str]] = []
        current_path: tuple[str, ...] = (self.default_heading,)
        section_start = 0
        cursor = 0

        for raw_line in text.splitlines(keepends=True):
            line_without_ending = raw_line.rstrip("\r\n")
            match = _HEADING.match(line_without_ending)
            if match:
                if text[section_start:cursor].strip():
                    sections.append(_Section(current_path, section_start, cursor))
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_path = tuple(item[1] for item in heading_stack)
                cursor += len(raw_line)
                section_start = cursor
            else:
                cursor += len(raw_line)

        if text[section_start:cursor].strip():
            sections.append(_Section(current_path, section_start, cursor))
        if not sections and text.strip():
            sections.append(_Section((self.default_heading,), 0, len(text)))
        return sections

    def _windows(self, section_start: int, section_end: int, text: str) -> list[tuple[int, int]]:
        windows: list[tuple[int, int]] = []
        cursor = section_start
        while cursor < section_end:
            tentative_end = min(cursor + self.max_chars, section_end)
            if tentative_end >= section_end:
                raw_end = section_end
            else:
                raw_end = self._find_break(text, cursor, tentative_end)

            start = self._skip_leading_space(text, cursor, raw_end)
            end = self._skip_trailing_space(text, start, raw_end)
            if start < end:
                windows.append((start, end))
            if raw_end >= section_end:
                break
            next_cursor = max(raw_end - self.overlap, cursor + 1)
            cursor = max(next_cursor, self._skip_leading_space(text, next_cursor, section_end))
            if cursor >= section_end:
                break
        return windows

    @staticmethod
    def _find_break(text: str, cursor: int, tentative_end: int) -> int:
        lower_bound = cursor + max(1, (tentative_end - cursor) // 2)
        for index in range(tentative_end - 1, lower_bound - 1, -1):
            if text[index] in _SENTENCE_BREAKS:
                return index + 1
        return tentative_end

    @staticmethod
    def _skip_leading_space(text: str, start: int, end: int) -> int:
        while start < end and text[start].isspace():
            start += 1
        return start

    @staticmethod
    def _skip_trailing_space(text: str, start: int, end: int) -> int:
        while end > start and text[end - 1].isspace():
            end -= 1
        return end
