from kemai_tutor.container import AppServices
from kemai_tutor.knowledge.parsing import DocumentParseError, parse_document


def test_demo_course_is_seeded_and_retrievable(services: AppServices) -> None:
    documents = services.knowledge.list_documents()

    assert len(documents) == 1
    assert documents[0].title == "《Python 程序设计》入门讲义"
    assert documents[0].chunk_count >= 8

    results = services.knowledge.search("列表和元组有什么区别")

    assert results
    assert "列表与元组" in results[0].heading
    assert "可变" in results[0].content
    assert 0 < results[0].score <= 1


def test_ingestion_is_idempotent_and_delete_cascades(services: AppServices) -> None:
    content = "# 新讲义\n## 文件操作\n使用 with 语句打开文件。"
    first, first_created = services.knowledge.ingest_text(
        title="文件操作补充", content=content, filename="extra.md"
    )
    second, second_created = services.knowledge.ingest_text(
        title="重复副本", content=content, filename="copy.md"
    )

    assert first_created is True
    assert second_created is False
    assert second.id == first.id

    services.knowledge.delete_document(first.id)
    assert services.knowledge.search("with 语句打开文件") == []


def test_out_of_domain_question_has_no_evidence(services: AppServices) -> None:
    assert services.knowledge.search("火星卫星的轨道周期如何计算") == []


def test_reindex_rebuilds_searchable_chunks(services: AppServices) -> None:
    original = services.knowledge.list_documents()[0]

    count = services.knowledge.reindex_all()

    assert count == 1
    reindexed = services.knowledge.list_documents()[0]
    assert reindexed.id != original.id
    assert reindexed.chunk_count == original.chunk_count
    assert services.knowledge.search("字典怎样通过键查值")[0].heading.endswith("字典与键值查找")


def test_text_and_pdf_parsers_extract_content() -> None:
    text_doc = parse_document("循环.txt", "for 循环用于重复执行。".encode())
    assert text_doc.title == "循环"
    assert "for 循环" in text_doc.text

    pdf = __import__("pymupdf").open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Python list is mutable")
    pdf_bytes = pdf.tobytes()
    pdf.close()
    pdf_doc = parse_document("slides.pdf", pdf_bytes)
    assert pdf_doc.source_type == "pdf"
    assert "Python list is mutable" in pdf_doc.text


def test_directory_rejects_unknown_file_type() -> None:
    try:
        parse_document("program.exe", b"not course material")
    except DocumentParseError as exc:
        assert ".md" in str(exc)
    else:
        raise AssertionError("不支持的文件类型应当报错")
