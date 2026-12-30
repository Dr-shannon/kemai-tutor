"""从上传文件提取可切片的课程文本。"""

from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    title: str
    text: str
    filename: str
    source_type: str


class DocumentParseError(ValueError):
    """文件类型不支持或内容无法读取。"""


def parse_document(filename: str, data: bytes, *, title: str | None = None) -> ParsedDocument:
    """支持 Markdown、纯文本和文本型 PDF；扫描版 PDF 需要 OCR，不在当前范围。"""

    safe_name = Path(filename).name
    suffix = Path(safe_name).suffix.lower()
    document_title = (title or Path(safe_name).stem or "未命名课程资料").strip()
    if suffix in {".md", ".markdown"}:
        text = _decode_text(data)
        source_type = "markdown"
    elif suffix == ".txt":
        text = f"# {document_title}\n\n{_decode_text(data)}"
        source_type = "text"
    elif suffix == ".pdf":
        text = _read_pdf(data)
        source_type = "pdf"
    else:
        raise DocumentParseError("仅支持 .md、.markdown、.txt 和文本型 .pdf 文件")
    if not text.strip():
        raise DocumentParseError("文件中没有可索引的文字")
    return ParsedDocument(document_title, text, safe_name, source_type)


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("文本编码无法识别，请转换为 UTF-8 后重试")


def _read_pdf(data: bytes) -> str:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF 对损坏文件可能抛出多种异常。
        raise DocumentParseError("PDF 文件损坏或无法读取") from exc
    pages: list[str] = []
    try:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            if page_text:
                pages.append(f"# 第 {page_number} 页\n\n{page_text}")
    finally:
        document.close()
    return "\n\n".join(pages)
