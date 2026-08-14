from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional

import fitz  # PyMuPDF
import pdfplumber
import pytesseract
from PIL import Image

from .chunker import SlidingWindowChunker, TextChunk
from .config_loader import AppConfig
from .logger import get_logger
from .utils import ensure_dir, hash_text


logger = get_logger("data_loader")


@dataclass
class ChunkRecord:
    chunk_id: str
    type: Literal["text", "image"]
    content: Optional[str]
    image_path: Optional[str]
    ocr_text: Optional[str]
    metadata: Dict[str, str]


class PDFProcessor:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.chunker = SlidingWindowChunker(
            max_tokens=config.chunking.max_tokens,
            overlap=config.chunking.overlap,
            min_chars=config.chunking.min_chars,
        )
        self.image_dir = ensure_dir(config.paths.image_dir)
        self.processed_dir = ensure_dir(config.paths.processed_dir)

    def run(self) -> List[ChunkRecord]:
        pdf_dir = Path(self.config.paths.raw_data_dir)
        if not pdf_dir.exists():
            raise FileNotFoundError(f"Raw data directory not found: {pdf_dir}")

        records: List[ChunkRecord] = []
        for pdf_path in sorted(pdf_dir.glob("*.pdf")):
            logger.info("Processing %s", pdf_path.name)
            records.extend(self._process_pdf(pdf_path))
        return records

    def _process_pdf(self, pdf_path: Path) -> List[ChunkRecord]:
        text_records = self._extract_text_chunks(pdf_path)
        image_records = self._extract_images(pdf_path)
        return text_records + image_records

    def _extract_text_chunks(self, pdf_path: Path) -> List[ChunkRecord]:
        chunks: List[ChunkRecord] = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                table_text = self._extract_tables(page)
                combined_text = (text + "\n" + table_text).strip()
                if not combined_text:
                    continue
                base_id = hash_text(f"{pdf_path.stem}_{page_number}")
                metadata = {
                    "source": pdf_path.name,
                    "page_number": str(page_number),
                    "type": "text",
                }
                for chunk in self.chunker.chunk(combined_text, base_id, metadata):
                    chunks.append(
                        ChunkRecord(
                            chunk_id=chunk.chunk_id,
                            type="text",
                            content=chunk.content,
                            image_path=None,
                            ocr_text=None,
                            metadata=chunk.metadata,
                        )
                    )
        logger.info("Extracted %s text chunks from %s", len(chunks), pdf_path.name)
        return chunks

    def _extract_tables(self, page: pdfplumber.page.Page) -> str:
        tables = page.extract_tables() or []
        rendered_tables: List[str] = []
        for table in tables:
            if not table:
                continue
            rows = [" | ".join(cell or "" for cell in row) for row in table]
            rendered_tables.append("\n".join(rows))
        return "\n\n".join(rendered_tables)

    def _extract_images(self, pdf_path: Path) -> List[ChunkRecord]:
        doc = fitz.open(pdf_path)
        image_records: List[ChunkRecord] = []
        for page_index, page in enumerate(doc, start=1):
            images = page.get_images(full=True)
            for image_idx, img in enumerate(images):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image.get("ext", "png")
                image_name = f"{pdf_path.stem}_p{page_index}_img{image_idx}.{image_ext}"
                image_path = self.image_dir / image_name
                with image_path.open("wb") as fp:
                    fp.write(image_bytes)

                pil_image = Image.open(io.BytesIO(image_bytes))
                ocr_text = None
                if self.config.pdf_processing.enable_ocr:
                    try:
                        ocr_text = pytesseract.image_to_string(
                            pil_image, lang=self.config.pdf_processing.languages
                        ).strip()
                    except Exception as exc:  # pylint: disable=broad-except
                        logger.warning("OCR failed for %s: %s", image_name, exc)
                metadata = {
                    "source": pdf_path.name,
                    "page_number": str(page_index),
                    "type": "image",
                }
                image_records.append(
                    ChunkRecord(
                        chunk_id=hash_text(f"{pdf_path.stem}_{page_index}_{image_idx}"),
                        type="image",
                        content=ocr_text,
                        image_path=str(image_path),
                        ocr_text=ocr_text,
                        metadata=metadata,
                    )
                )
        logger.info("Extracted %s images from %s", len(image_records), pdf_path.name)
        return image_records


__all__ = ["PDFProcessor", "ChunkRecord"]
