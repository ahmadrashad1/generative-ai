from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from .logger import get_logger
from .utils import l2_normalize

logger = get_logger("embedder")


class TextEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        logger.info("Loading text embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def get_sentence_embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        try:
            return self.model.get_sentence_embedding_dimension()
        except AttributeError:
            # Fallback: encode a dummy text to get dimension
            dummy_emb = self.model.encode(["dummy"], convert_to_numpy=True)
            return int(dummy_emb.shape[1])

    def encode(self, texts: Sequence[str], normalize: bool = True) -> np.ndarray:
        embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > self.batch_size,
        )
        if normalize:
            embeddings = l2_normalize(embeddings)
        return embeddings


class VisionEmbedder:
    def __init__(self, model_name: str, batch_size: int = 8) -> None:
        logger.info("Loading vision-language model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def get_sentence_embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        try:
            dim = self.model.get_sentence_embedding_dimension()
            if dim is not None:
                return dim
        except AttributeError:
            pass
        # Fallback: encode a dummy text to get dimension
        dummy_emb = self.model.encode(["dummy"], convert_to_numpy=True)
        return int(dummy_emb.shape[1])

    def encode_images(self, image_paths: Sequence[str], normalize: bool = True) -> np.ndarray:
        pil_images: List[Image.Image] = []
        for path in image_paths:
            img = Image.open(Path(path)).convert("RGB")
            pil_images.append(img)
        embeddings = self.model.encode(
            images=pil_images,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(image_paths) > self.batch_size,
        )
        if normalize:
            embeddings = l2_normalize(embeddings)
        return embeddings

    def encode_text(self, texts: Sequence[str], normalize: bool = True) -> np.ndarray:
        embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > self.batch_size,
        )
        if normalize:
            embeddings = l2_normalize(embeddings)
        return embeddings
