"""Rebuild the image index."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import MultimodalRAGPipeline
from src.utils import load_jsonl

def main():
    pipeline = MultimodalRAGPipeline()
    chunks = load_jsonl("artifacts/chunks/chunks.jsonl")
    img_chunks = [c for c in chunks if c["type"] == "image"]
    print(f"Found {len(img_chunks)} image chunks")
    
    if img_chunks:
        print("Rebuilding image index...")
        pipeline.index(chunks)
        print("Image index rebuilt successfully!")
    else:
        print("No image chunks to index")

if __name__ == "__main__":
    main()

