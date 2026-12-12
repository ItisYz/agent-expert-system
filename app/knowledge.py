"""Chroma 知识库：加载、切分、向量化、检索。"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.embeddings import build_embeddings

COLLECTION_NAME = "industrial_expert_kb"
_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class RetrievalHit:
    content: str
    source: str
    title: str
    score: float
    chunk_id: str

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "title": self.title,
            "score": round(self.score, 4),
            "content": self.content,
            "chunk_id": self.chunk_id,
        }


class KnowledgeBase:
    """封装 Chroma，提供幂等初始化和检索。"""

    def __init__(self, settings: Settings, embeddings: Embeddings | None = None) -> None:
        self.settings = settings
        self.embeddings = embeddings or build_embeddings(settings)
        self._store: Chroma | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def _get_store(self) -> Chroma:
        if self._store is None:
            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._store = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=str(self.settings.chroma_dir),
                collection_metadata={"hnsw:space": "cosine"},
            )
        return self._store

    def _count(self, store: Chroma) -> int:
        try:
            return int(store._collection.count())  # Chroma 的稳定内部接口
        except Exception:
            try:
                return len(store.get(limit=1).get("ids", []))
            except Exception:
                return 0

    def reset(self) -> None:
        """删除当前 collection 与持久化目录，用于重建索引。"""
        with self._lock:
            if self._store is not None:
                try:
                    self._store.delete_collection()
                except Exception:
                    pass
                self._store = None
            if self.settings.chroma_dir.exists():
                shutil.rmtree(self.settings.chroma_dir, ignore_errors=True)

    def ensure_ready(self, force_reingest: bool = False) -> dict:
        """确保索引存在；首次启动自动导入 data/knowledge 下的 Markdown。"""
        with self._lock:
            if force_reingest:
                self.reset()

            store = self._get_store()
            if force_reingest or self._count(store) == 0:
                documents = self._load_documents()
                if not documents:
                    raise FileNotFoundError(
                        f"知识库目录为空：{self.settings.knowledge_dir}。"
                        "请先放入 .md 文档。"
                    )
                chunks = self._split(documents)
                ids = [self._chunk_id(chunk, index) for index, chunk in enumerate(chunks)]
                store.add_documents(chunks, ids=ids)
            return self.stats()

    # ------------------------------------------------------------------
    # 导入
    # ------------------------------------------------------------------
    def _load_documents(self) -> list[Document]:
        documents: list[Document] = []
        for path in sorted(self.settings.knowledge_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            match = _TITLE_RE.search(text)
            title = match.group(1).strip() if match else path.stem
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "title": title,
                        "path": str(path),
                    },
                )
            )
        return documents

    def _split(self, documents: list[Document]) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n## ", "\n### ", "\n\n", "\n", "。", "；", " ", ""],
            add_start_index=True,
        )
        return splitter.split_documents(documents)

    @staticmethod
    def _chunk_id(chunk: Document, index: int) -> str:
        raw = f"{chunk.metadata.get('source', '')}|{chunk.metadata.get('start_index', index)}|{chunk.page_content}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]

    def add_text(self, title: str, content: str, source: str | None = None) -> dict:
        """运行时向知识库追加一段文本（Web 上传 / API 导入）。"""
        with self._lock:
            store = self._get_store()
            safe_source = source or f"upload_{hashlib.sha1(title.encode()).hexdigest()[:8]}.md"
            document = Document(
                page_content=content.strip(),
                metadata={"source": safe_source, "title": title, "path": "upload"},
            )
            chunks = self._split([document])
            for index, chunk in enumerate(chunks):
                chunk.metadata["source"] = safe_source
                chunk.metadata["title"] = title
            ids = [
                f"upload-{hashlib.sha1((safe_source + str(index) + chunk.page_content).encode()).hexdigest()[:24]}"
                for index, chunk in enumerate(chunks)
            ]
            store.add_documents(chunks, ids=ids)
            return {
                "title": title,
                "source": safe_source,
                "chunks_added": len(chunks),
                "total_chunks": self._count(store),
            }

    # ------------------------------------------------------------------
    # 检索 / 统计
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        query = query.strip()
        if not query:
            return []
        self.ensure_ready()
        k = max(1, min(top_k or self.settings.top_k, 8))
        store = self._get_store()
        try:
            pairs = store.similarity_search_with_relevance_scores(query, k=k)
        except Exception:
            # 某些 Chroma 版本 / 距离度量下 relevance 接口不可用，退化为普通相似度检索
            docs = store.similarity_search(query, k=k)
            pairs = [(doc, 0.0) for doc in docs]

        hits: list[RetrievalHit] = []
        for document, score in pairs:
            metadata = document.metadata or {}
            hits.append(
                RetrievalHit(
                    content=document.page_content,
                    source=str(metadata.get("source", "unknown")),
                    title=str(metadata.get("title", metadata.get("source", "知识库"))),
                    score=float(score or 0.0),
                    chunk_id=str(metadata.get("start_index", "")),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits

    def stats(self) -> dict:
        store = self._get_store()
        chunks = self._count(store)
        sources: set[str] = set()
        try:
            rows = store.get(include=["metadatas"])
            for metadata in rows.get("metadatas") or []:
                if metadata and metadata.get("source"):
                    sources.add(str(metadata["source"]))
        except Exception:
            pass
        return {
            "collection": COLLECTION_NAME,
            "chunks": chunks,
            "documents": len(sources),
            "sources": sorted(sources),
            "embedding_provider": self.settings.embedding_provider,
            "embedding_dimensions": self.settings.embedding_dimensions,
        }

    def export_hits(self, query: str, top_k: int | None = None) -> str:
        """用于 Tool 返回的 JSON 文本。"""
        hits = self.search(query, top_k=top_k)
        return json.dumps(
            {
                "query": query,
                "hits": [hit.as_dict() for hit in hits],
                "usage_hint": "引用时请保留 source 与原文关键阈值，不要编造未检索到的内容。",
            },
            ensure_ascii=False,
            indent=2,
        )
