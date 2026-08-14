"""Quick test script to verify pipeline components work."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config_loader import ConfigLoader
from src.data_loader import PDFProcessor
from src.embedder import TextEmbedder, VisionEmbedder

def main():
    config = ConfigLoader().config
    print("[OK] Config loaded")
    
    processor = PDFProcessor(config)
    print("[OK] PDFProcessor initialized")
    
    # Test with just first PDF
    pdf_dir = Path(config.paths.raw_data_dir)
    pdfs = list(pdf_dir.glob("*.pdf"))
    if pdfs:
        print(f"[OK] Found {len(pdfs)} PDFs")
        test_pdf = pdfs[0]
        print(f"  Testing with: {test_pdf.name}")
        chunks = processor._process_pdf(test_pdf)
        print(f"[OK] Extracted {len(chunks)} chunks from first PDF")
        text_chunks = [c for c in chunks if c.type == "text"]
        image_chunks = [c for c in chunks if c.type == "image"]
        print(f"  - Text chunks: {len(text_chunks)}")
        print(f"  - Image chunks: {len(image_chunks)}")
    
    text_embedder = TextEmbedder(config.embeddings.text_model)
    print("[OK] TextEmbedder loaded")
    dim = text_embedder.get_sentence_embedding_dimension()
    print(f"  - Text embedding dimension: {dim}")
    
    vision_embedder = VisionEmbedder(config.embeddings.vision_model)
    print("[OK] VisionEmbedder loaded")
    dim = vision_embedder.get_sentence_embedding_dimension()
    print(f"  - Vision embedding dimension: {dim}")
    
    print("\n[OK] All components initialized successfully!")

if __name__ == "__main__":
    main()

