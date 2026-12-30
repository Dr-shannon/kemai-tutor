import math

from kemai_tutor.llm.embeddings import HashEmbedding


def similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def test_hash_embedding_is_deterministic_and_normalized() -> None:
    embedding = HashEmbedding(384)

    first = embedding.embed_query("列表和元组有什么区别")
    second = embedding.embed_query("列表和元组有什么区别")

    assert first == second
    assert len(first) == 384
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0, rel_tol=1e-7)


def test_hash_embedding_prefers_related_course_text() -> None:
    embedding = HashEmbedding(384)
    query = embedding.embed_query("列表和元组有什么区别")
    related = embedding.embed_query("列表可以修改，元组创建后不能修改。")
    unrelated = embedding.embed_query("量子纠缠是微观粒子的物理现象。")

    assert similarity(query, related) > similarity(query, unrelated)
