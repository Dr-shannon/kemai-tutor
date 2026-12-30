"""课程资料的领域模型。"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TextChunk:
    """可独立检索、可追溯到原文位置的课程片段。"""

    chunk_id: str
    document_id: str
    content: str
    heading_path: tuple[str, ...]
    start_char: int
    end_char: int

    @property
    def heading_text(self) -> str:
        """把章节路径转成适合写入提示词和引用的文字。"""

        return " / ".join(self.heading_path)
