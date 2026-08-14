import argparse

from src.pipeline import MultimodalRAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS indices for multimodal RAG")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--force", action="store_true", help="Re-run ingestion even if cache exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = MultimodalRAGPipeline(config_path=args.config)
    chunks = pipeline.ingest(force=args.force)
    pipeline.index(chunks)


if __name__ == "__main__":
    main()
