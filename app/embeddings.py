"""Embedding 实现。

默认的 HashingEmbeddings 不依赖任何外部模型或 API：
- 对中文做「单字 + 二元/三元字符组合」哈希；
- 对英文/数字做词级哈希；
- 使用带符号的 hashing trick 投影到固定维度并 L2 归一化。

它不是语义向量模型，但对本 Demo 的中文运维文档可以完成可用的词面检索，
并且能保证「克隆项目后无需任何 Key 就能把 RAG 跑起来」。
生产环境请设置 EMBEDDING_PROVIDER=openai 或替换为 BGE / M3E 等中文向量模型。
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

from langchain_core.embeddings import Embeddings

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-]*|\d+(?:\.\d+)?")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """把中英文混合文本切成可哈希的检索单元。"""
    text = text.lower()
    tokens: list[str] = _WORD_RE.findall(text)

    chars = _CJK_RE.findall(text)
    tokens.extend(chars)
    tokens.extend(a + b for a, b in zip(chars, chars[1:]))
    tokens.extend(a + b + c for a, b, c in zip(chars, chars[1:], chars[2:]))

    # 数字/单位等（如 7.8、mpa）保留；避免空串
    return [token for token in tokens if token]


def _stable_hash(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


class HashingEmbeddings(Embeddings):
    """零外部依赖的本地哈希向量。"""

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions < 32:
            raise ValueError("dimensions 至少为 32")
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            hashed = _stable_hash(token)
            index = hashed % self.dimensions
            sign = 1.0 if (hashed >> 63) & 1 else -1.0
            # 二元/三元片段比单字更有区分度，给予更高权重
            weight = 1.0 + 0.35 * max(0, len(token) - 1)
            vector[index] += sign * weight

        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0:
            vector = [value / norm for value in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings) -> Embeddings:
    """根据配置创建 Embedding。"""
    if settings.embedding_provider == "hash":
        return HashingEmbeddings(dimensions=settings.embedding_dimensions)

    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        api_key = settings.effective_embedding_api_key
        if not api_key:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=openai 需要 EMBEDDING_API_KEY 或 LLM_API_KEY。"
            )
        kwargs: dict = {
            "model": settings.embedding_model,
            "api_key": api_key,
        }
        if settings.embedding_base_url:
            kwargs["base_url"] = settings.embedding_base_url
        # 仅 OpenAI 原生 text-embedding-3-* 支持 dimensions 参数，
        # 第三方兼容端点不支持时请去掉该配置。
        if settings.embedding_model.startswith("text-embedding-3"):
            kwargs["dimensions"] = settings.embedding_dimensions
        return OpenAIEmbeddings(**kwargs)

    raise ValueError(f"未知 EMBEDDING_PROVIDER: {settings.embedding_provider}")


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    """测试和离线排查用的小工具。"""
    a = list(left)
    b = list(right)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
