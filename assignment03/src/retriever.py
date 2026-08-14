from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config_loader import AppConfig
from .embedder import TextEmbedder, VisionEmbedder
from .logger import get_logger
from .vector_store import FaissVectorStore

logger = get_logger("retriever")


@dataclass
class RetrievedChunk:
    metadata: Dict
    score: float


class MultimodalRetriever:
    def __init__(
        self,
        config: AppConfig,
        text_store: FaissVectorStore,
        image_store: FaissVectorStore,
        text_embedder: TextEmbedder,
        vision_embedder: VisionEmbedder,
    ) -> None:
        self.config = config
        self.text_store = text_store
        self.image_store = image_store
        self.text_embedder = text_embedder
        self.vision_embedder = vision_embedder

    def search(
        self,
        query: str,
        image_path: Optional[str] = None,
        strategy: str = "hybrid",
    ) -> List[RetrievedChunk]:
        if strategy == "image" and not image_path:
            raise ValueError("Image path must be provided for image-only search")

        results: List[RetrievedChunk] = []
        if strategy in {"text", "hybrid"}:
            results.extend(self._text_search(query))
        if (strategy in {"image", "hybrid"}) and self.image_store.size:
            if image_path:
                results.extend(self._image_query(image_path))
            else:
                # text query searching image store via CLIP text encoder
                results.extend(self._image_search_from_text(query))
        ranked = sorted(results, key=lambda item: item.score, reverse=True)
        seen = set()
        deduped: List[RetrievedChunk] = []
        for item in ranked:
            chunk_id = item.metadata.get("chunk_id")
            if chunk_id in seen:
                continue
            deduped.append(item)
            seen.add(chunk_id)
        top_k = max(self.config.retrieval.text_top_k, self.config.retrieval.image_top_k)
        return deduped[:top_k]

    def _text_search(self, query: str) -> List[RetrievedChunk]:
        if not self.text_store.size:
            return []
        query_emb = self.text_embedder.encode([query])
        scores, metas = self.text_store.search(query_emb, self.config.retrieval.text_top_k)
        return self._to_chunks(scores[0], metas[0])

    def _image_search_from_text(self, query: str) -> List[RetrievedChunk]:
        if not self.image_store.size:
            return []
        query_emb = self.vision_embedder.encode_text([query])
        scores, metas = self.image_store.search(query_emb, self.config.retrieval.image_top_k)
        weighted_scores = scores[0] * self.config.retrieval.hybrid_weight
        return self._to_chunks(weighted_scores, metas[0])

    def _image_query(self, image_path: str) -> List[RetrievedChunk]:
        if not self.image_store.size:
            return []
        query_emb = self.vision_embedder.encode_images([image_path])
        scores, metas = self.image_store.search(query_emb, self.config.retrieval.image_top_k)
        return self._to_chunks(scores[0], metas[0])

    def _to_chunks(self, scores: np.ndarray, metas: Sequence[Dict]) -> List[RetrievedChunk]:
        chunks: List[RetrievedChunk] = []
        for score, meta in zip(scores, metas):
            chunks.append(RetrievedChunk(metadata=meta, score=float(score)))
        return chunks
