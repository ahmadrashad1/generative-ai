from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


@dataclass
class TextChunk:
    content: str
    chunk_id: str
    metadata: Dict[str, str]


class SlidingWindowChunker:
    def __init__(self, max_tokens: int = 220, overlap: int = 40, min_chars: int = 200) -> None:
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.min_chars = min_chars

    def _tokenize(self, text: str) -> List[str]:
        return nltk.sent_tokenize(text)

    def chunk(self, text: str, base_id: str, metadata: Dict[str, str]) -> List[TextChunk]:
        sentences = self._tokenize(text)
        chunks: List[TextChunk] = []
        buffer: List[str] = []
        token_count = 0
        chunk_idx = 0

        for sentence in sentences:
            tokens = sentence.split()
            if token_count + len(tokens) > self.max_tokens and buffer:
                chunk_text = " ".join(buffer).strip()
                if len(chunk_text) >= self.min_chars:
                    chunks.append(
                        TextChunk(
                            content=chunk_text,
                            chunk_id=f"{base_id}_chunk_{chunk_idx}",
                            metadata={**metadata, "chunk_index": str(chunk_idx)},
                        )
                    )
                    chunk_idx += 1
                buffer = buffer[-self.overlap :]
                token_count = sum(len(s.split()) for s in buffer)
            buffer.append(sentence)
            token_count += len(tokens)

        if buffer:
            chunk_text = " ".join(buffer).strip()
            if len(chunk_text) >= self.min_chars:
                chunks.append(
                    TextChunk(
                        content=chunk_text,
                        chunk_id=f"{base_id}_chunk_{chunk_idx}",
                        metadata={**metadata, "chunk_index": str(chunk_idx)},
                    )
                )

        return chunks
