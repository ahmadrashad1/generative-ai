import argparse
import json
from pathlib import Path

from src.pipeline import MultimodalRAGPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run a sample query against the multimodal RAG pipeline")
    parser.add_argument("query", help="User query text")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image", help="Optional image path", default=None)
    parser.add_argument(
        "--strategy",
        choices=["hybrid", "text", "image"],
        default="hybrid",
        help="Retrieval strategy",
    )
    parser.add_argument(
        "--prompt",
        choices=["cot", "zero-shot", "few-shot"],
        default="cot",
        help="Prompting strategy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = MultimodalRAGPipeline(config_path=args.config)
    pipeline.load_indexes()
    response = pipeline.query(
        query_text=args.query,
        image_path=args.image,
        retrieval_strategy=args.strategy,
        prompt_strategy=args.prompt,
    )
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
