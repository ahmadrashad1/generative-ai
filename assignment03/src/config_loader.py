from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import BaseModel, Field


class Paths(BaseModel):
    raw_data_dir: str = Field(..., description="Directory containing input PDFs")
    processed_dir: str
    image_dir: str
    cache_dir: str
    index_dir: str
    logs_dir: str
    prompt_log: str


class Embeddings(BaseModel):
    text_model: str
    vision_model: str


class Retrieval(BaseModel):
    text_top_k: int = 5
    image_top_k: int = 4
    hybrid_weight: float = 0.6


class Chunking(BaseModel):
    max_tokens: int = 220
    overlap: int = 40
    min_chars: int = 200
    sentence_tokenizer: str = "punkt"


class PdfProcessing(BaseModel):
    dpi: int = 300
    enable_ocr: bool = True
    languages: str = "eng"


class LLMConfig(BaseModel):
    model_name: str
    max_new_tokens: int = 256
    temperature: float = 0.2
    chain_of_thought: bool = True


class UIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8501
    enable_image_upload: bool = True


class VisualizationConfig(BaseModel):
    sample_size: int = 500
    random_state: int = 42


class AppConfig(BaseModel):
    paths: Paths
    embeddings: Embeddings
    retrieval: Retrieval
    chunking: Chunking
    pdf_processing: PdfProcessing
    llm: LLMConfig
    ui: UIConfig
    visualization: VisualizationConfig


class ConfigLoader:
    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        self._data = self._load()
        self.config = AppConfig(**self._data)

    def _load(self) -> Dict[str, Any]:
        with self.config_path.open("r", encoding="utf-8") as fp:
            return yaml.safe_load(fp)

    def as_dict(self) -> Dict[str, Any]:
        return self._data


__all__ = [
    "ConfigLoader",
    "AppConfig",
    "Paths",
    "Embeddings",
    "Retrieval",
    "Chunking",
    "PdfProcessing",
    "LLMConfig",
    "UIConfig",
    "VisualizationConfig",
]
