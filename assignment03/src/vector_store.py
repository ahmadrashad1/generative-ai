from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import faiss
import numpy as np

from .logger import get_logger
from .utils import ensure_dir

logger = get_logger("vector_store")


class FaissVectorStore:
    def __init__(self, dim: int, index_path: str, metadata_path: str) -> None:
        self.dim = int(dim)  # Ensure Python int for FAISS
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        ensure_dir(self.index_path.parent)
        ensure_dir(self.metadata_path.parent)
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata: List[Dict] = []

    @property
    def size(self) -> int:
        return self.index.ntotal

    def build(self, embeddings: np.ndarray, metadata: Sequence[Dict]) -> None:
        assert embeddings.shape[0] == len(metadata), "Embeddings and metadata mismatch"
        logger.info("Building FAISS index with %s vectors", embeddings.shape[0])
        self.index.reset()
        self.index.add(self._as_float32(embeddings))
        self.metadata = list(metadata)

    def add(self, embeddings: np.ndarray, metadata: Sequence[Dict]) -> None:
        logger.info("Adding %s vectors to FAISS index", embeddings.shape[0])
        self.index.add(self._as_float32(embeddings))
        self.metadata.extend(metadata)

    def save(self) -> None:
        logger.info("Saving index to %s", self.index_path)
        faiss.write_index(self.index, str(self.index_path))
        with self.metadata_path.open("w", encoding="utf-8") as fp:
            json.dump(self.metadata, fp, ensure_ascii=False, indent=2)

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        logger.info("Loading FAISS index from %s", self.index_path)
        self.index = faiss.read_index(str(self.index_path))
        with self.metadata_path.open("r", encoding="utf-8") as fp:
            self.metadata = json.load(fp)

    def search(self, queries: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, List[List[Dict]]]:
        scores, indices = self.index.search(self._as_float32(queries), top_k)
        results: List[List[Dict]] = []
        for neighbors in indices:
            neighbor_meta = []
            for idx in neighbors:
                if idx == -1 or idx >= len(self.metadata):
                    continue
                neighbor_meta.append(self.metadata[idx])
            results.append(neighbor_meta)
        return scores, results

    def _as_float32(self, array: np.ndarray) -> np.ndarray:
        if array.dtype != np.float32:
            return array.astype("float32")
        return array
