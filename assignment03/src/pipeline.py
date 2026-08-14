from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from .config_loader import ConfigLoader
from .data_loader import ChunkRecord, PDFProcessor
from .embedder import TextEmbedder, VisionEmbedder
from .generator import ResponseGenerator
from .logger import get_logger
from .retriever import MultimodalRetriever
from .utils import load_jsonl, save_jsonl
from .vector_store import FaissVectorStore

logger = get_logger("pipeline")


class MultimodalRAGPipeline:
    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config = ConfigLoader(config_path).config
        self.processor = PDFProcessor(self.config)
        self.text_embedder = TextEmbedder(self.config.embeddings.text_model)
        self.vision_embedder = VisionEmbedder(self.config.embeddings.vision_model)
        text_dim = self.text_embedder.get_sentence_embedding_dimension()
        vis_dim = self.vision_embedder.get_sentence_embedding_dimension()
        index_dir = Path(self.config.paths.index_dir)
        self.text_store = FaissVectorStore(
            dim=text_dim,
            index_path=index_dir / "text.index",
            metadata_path=index_dir / "text_metadata.json",
        )
        self.image_store = FaissVectorStore(
            dim=vis_dim,
            index_path=index_dir / "image.index",
            metadata_path=index_dir / "image_metadata.json",
        )
        self.generator = ResponseGenerator(self.config)
        self.retriever = MultimodalRetriever(
            config=self.config,
            text_store=self.text_store,
            image_store=self.image_store,
            text_embedder=self.text_embedder,
            vision_embedder=self.vision_embedder,
        )
        self.chunk_cache = Path(self.config.paths.processed_dir) / "chunks.jsonl"

    def ingest(self, force: bool = False) -> List[Dict]:
        if self.chunk_cache.exists() and not force:
            logger.info("Loading cached chunks from %s", self.chunk_cache)
            return load_jsonl(self.chunk_cache)
        chunks = self.processor.run()
        payload = [self._record_to_dict(chunk) for chunk in chunks]
        save_jsonl(payload, self.chunk_cache)
        logger.info("Persisted %s chunks", len(payload))
        return payload

    def index(self, chunks: Optional[List[Dict]] = None) -> None:
        if chunks is None:
            chunks = load_jsonl(self.chunk_cache)
        text_chunks = [c for c in chunks if c["type"] == "text"]
        image_chunks = [c for c in chunks if c["type"] == "image"]

        if text_chunks:
            text_embeddings = self.text_embedder.encode([c["content"] for c in text_chunks])
            text_metadata = [self._metadata_for_store(c) for c in text_chunks]
            self.text_store.build(text_embeddings, text_metadata)
            self.text_store.save()
        else:
            logger.warning("No text chunks available for indexing")

        if image_chunks:
            images = [c["image_path"] for c in image_chunks]
            image_embeddings = self.vision_embedder.encode_images(images)
            image_metadata = [self._metadata_for_store(c) for c in image_chunks]
            self.image_store.build(image_embeddings, image_metadata)
            self.image_store.save()
        else:
            logger.warning("No image chunks available for indexing")

    def load_indexes(self) -> None:
        if self.text_store.index_path.exists():
            self.text_store.load()
        else:
            logger.warning("Text index not found at %s", self.text_store.index_path)

        if self.image_store.index_path.exists():
            self.image_store.load()
        else:
            logger.warning("Image index not found at %s", self.image_store.index_path)

    def query(
        self,
        query_text: str,
        image_path: Optional[str] = None,
        retrieval_strategy: str = "hybrid",
        prompt_strategy: str = "cot",
    ) -> Dict:
        retrieved = self.retriever.search(query_text, image_path=image_path, strategy=retrieval_strategy)
        contexts = [{**item.metadata, "score": item.score} for item in retrieved]
        answer = self.generator.generate(query_text, contexts, strategy=prompt_strategy)
        return {
            "answer": answer,
            "contexts": contexts,
        }

    def _record_to_dict(self, record: ChunkRecord) -> Dict:
        return {
            "chunk_id": record.chunk_id,
            "type": record.type,
            "content": record.content,
            "image_path": record.image_path,
            "ocr_text": record.ocr_text,
            "metadata": record.metadata,
            **record.metadata,
        }

    def _metadata_for_store(self, chunk: Dict) -> Dict:
        return {
            "chunk_id": chunk["chunk_id"],
            "type": chunk["type"],
            "content": chunk.get("content") or chunk.get("ocr_text"),
            "image_path": chunk.get("image_path"),
            "source": chunk.get("source"),
            "page_number": chunk.get("page_number"),
        }
