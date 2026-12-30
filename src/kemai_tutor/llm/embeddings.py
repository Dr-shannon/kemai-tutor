"""Embedding 适配器：离线哈希基线，以及 OpenAI 兼容的真实向量模型。"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from openai import OpenAI

from kemai_tutor.config import Settings

_TOKEN_RUN = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")
_CJK = re.compile(r"^[\u4e00-\u9fff]+$")


class EmbeddingProvider(Protocol):
    dimension: int
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedding:
    """无密钥的词法特征向量，适合离线演示与自动化测试。"""

    name = "local-hash-v1"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token, weight in self._features(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "big")
            index = number % self.dimension
            sign = 1.0 if (number >> 8) & 1 else -1.0
            vector[index] += sign * weight
        return _l2_normalize(vector)

    @staticmethod
    def _features(text: str) -> list[tuple[str, float]]:
        features: list[tuple[str, float]] = []
        for run in _TOKEN_RUN.findall(text.lower()):
            if _CJK.match(run):
                features.extend((character, 0.35) for character in run)
                if len(run) == 1:
                    features.append((run, 0.5))
                else:
                    features.extend((run[index : index + 2], 1.0) for index in range(len(run) - 1))
            else:
                features.append((run, 1.25))
                if len(run) >= 4:
                    features.extend((run[index : index + 3], 0.25) for index in range(len(run) - 2))
        return features


class OpenAIEmbedding:
    """使用 OpenAI Embeddings API；dimension 固定为数据库的 384 维。"""

    name = "openai-embedding"

    def __init__(self, settings: Settings) -> None:
        if settings.llm_api_key is None:
            raise ValueError("embedding_provider=openai 时必须设置 KEMAI_LLM_API_KEY")
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.client = OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url or None,
            timeout=settings.llm_timeout_seconds,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimension,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend([float(number) for number in item.embedding] for item in ordered)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "openai":
        return OpenAIEmbedding(settings)
    return HashEmbedding(settings.embedding_dimension)


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(number * number for number in vector))
    if norm == 0:
        return vector
    return [number / norm for number in vector]
