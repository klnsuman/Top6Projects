"""Chroma persistence and sentence-transformer embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_VECTOR_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
load_dotenv(Path(__file__).resolve().parents[3] / ".env")


def _sentence_transformer_class() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install the optional retrieval packages: pip install -r enterprise_search/requirements.txt") from exc
    return SentenceTransformer


def _collection_name(model_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", model_name).strip("-").lower()[:40]
    suffix = hashlib.sha1(model_name.encode()).hexdigest()[:8]
    return f"enterprise-{slug}-{suffix}"


class SemanticStore:
    def __init__(self, path: str | Path = DEFAULT_VECTOR_DIR, model_name: str | None = None, backend: str = "chroma"):
        sentence_transformer = _sentence_transformer_class()
        self.model_name = model_name or os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        if backend not in {"chroma", "faiss"}:
            raise ValueError("vector backend must be chroma or faiss")
        self.backend = backend
        self.model = sentence_transformer(self.model_name)
        if backend == "chroma":
            try:
                import chromadb
            except ImportError as exc:
                raise RuntimeError("Install Chroma with: pip install -r enterprise_search/requirements.txt") from exc
            self.client = chromadb.PersistentClient(path=str(path))
            self.collection = self.client.get_or_create_collection(
                _collection_name(self.model_name), metadata={"hnsw:space": "cosine"}
            )
        else:
            try:
                import faiss
            except ImportError as exc:
                raise RuntimeError("Install the FAISS option with: pip install -r enterprise_search/requirements-faiss.txt") from exc
            self.faiss = faiss
            self.store_dir = Path(path) / _collection_name(self.model_name)
            self.store_dir.mkdir(parents=True, exist_ok=True)
            self.index_path = self.store_dir / "index.faiss"
            self.mapping_path = self.store_dir / "mapping.json"
            if self.index_path.exists() and self.mapping_path.exists():
                self.index = faiss.read_index(str(self.index_path))
                self.id_to_chunk = {int(key): value for key, value in json.loads(self.mapping_path.read_text()).items()}
            else:
                dimension = self.model.get_sentence_embedding_dimension()
                self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
                self.id_to_chunk: dict[int, str] = {}

    def upsert(self, rows: list[dict[str, Any]], batch_size: int = 128) -> None:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            texts = [row["content"] for row in batch]
            encoded = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            if self.backend == "chroma":
                self.collection.upsert(
                    ids=[row["chunk_id"] for row in batch],
                    embeddings=encoded.tolist(),
                    documents=texts,
                    metadatas=[
                        {key: row[key] for key in ("doc_id", "source_type", "title", "chunk_index")}
                        for row in batch
                    ],
                )
                continue
            import numpy as np

            numeric_ids = [self._numeric_id(row["chunk_id"]) for row in batch]
            for numeric_id, row in zip(numeric_ids, batch):
                self.index.remove_ids(np.asarray([numeric_id], dtype="int64"))
                self.id_to_chunk[numeric_id] = row["chunk_id"]
            self.index.add_with_ids(np.asarray(encoded, dtype="float32"), np.asarray(numeric_ids, dtype="int64"))
            self.faiss.write_index(self.index, str(self.index_path))
            self.mapping_path.write_text(json.dumps(self.id_to_chunk), encoding="utf-8")

    @staticmethod
    def _numeric_id(chunk_id: str) -> int:
        return int.from_bytes(hashlib.sha256(chunk_id.encode()).digest()[:8], "big") & ((1 << 63) - 1)

    def search(self, query: str, top_k: int = 20, db_path: str | Path | None = None) -> list[dict[str, Any]]:
        vector = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        if self.backend == "chroma":
            result = self.collection.query(query_embeddings=[vector], n_results=max(1, top_k), include=["documents", "metadatas", "distances"])
            found = []
            ids = result.get("ids", [[]])[0]
            for index, chunk_id in enumerate(ids):
                metadata = result["metadatas"][0][index]
                found.append({
                    "chunk_id": chunk_id,
                    "doc_id": metadata["doc_id"],
                    "source_type": metadata["source_type"],
                    "title": metadata["title"],
                    "chunk_index": int(metadata["chunk_index"]),
                    "content": result["documents"][0][index],
                    "score": float(result["distances"][0][index]),
                })
            return found
        import numpy as np
        from .index import connect

        if self.index.ntotal == 0:
            return []
        scores, numeric_ids = self.index.search(np.asarray([vector], dtype="float32"), max(1, top_k))
        chunk_ids = [self.id_to_chunk.get(int(value)) for value in numeric_ids[0] if int(value) >= 0]
        if not chunk_ids or db_path is None:
            return []
        conn = connect(db_path)
        try:
            placeholders = ",".join("?" for _ in chunk_ids)
            rows = {row["chunk_id"]: dict(row) for row in conn.execute(
                f"SELECT chunk_id,doc_id,source_type,title,chunk_index,content FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            )}
            found = []
            for rank, numeric_id in enumerate(numeric_ids[0]):
                chunk_id = self.id_to_chunk.get(int(numeric_id))
                if chunk_id in rows:
                    found.append(rows[chunk_id] | {"score": float(scores[0][rank])})
            return found
        finally:
            conn.close()
