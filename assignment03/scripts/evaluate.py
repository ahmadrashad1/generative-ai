import argparse
import json
import time
from pathlib import Path

import numpy as np

from evaluation.metrics import (
    compute_retrieval_report,
    compute_text_quality_metrics,
    visualize_embeddings,
)
from src.pipeline import MultimodalRAGPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality and visualize embeddings")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--queries", nargs="*", help="Queries for evaluation")
    parser.add_argument("--output", default="visualizations/eval_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = MultimodalRAGPipeline(config_path=args.config)
    chunk_data = pipeline.ingest(force=False)
    pipeline.index(chunk_data)

    # visualize textual embeddings
    text_chunks = [c for c in chunk_data if c["type"] == "text"]
    if text_chunks:
        embeddings = pipeline.text_embedder.encode([c["content"] for c in text_chunks[:500]])
        labels = [c["source"] for c in text_chunks[:500]]
        visualize_embeddings(embeddings, labels, "visualizations/embedding_space.png")

    report_path = Path(args.output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {}

    queries = args.queries or [
        "Summarize the key financial indicators for 2023-24",
        "What are the FYP evaluation milestones?",
        "Provide insights from the financial charts",
    ]

    pipeline.load_indexes()
    for query in queries:
        start = time.perf_counter()
        response = pipeline.query(query_text=query)
        latency = time.perf_counter() - start
        scores = np.array([ctx.get("score", 0.0) for ctx in response["contexts"]])
        reference = " ".join(
            filter(
                None,
                [(ctx.get("content") or ctx.get("ocr_text") or "").strip() for ctx in response["contexts"]],
            )
        )
        report[query] = {
            "answer": response["answer"],
            "retrieval_metrics": compute_retrieval_report(scores) if len(scores) else {},
            "generation_metrics": compute_text_quality_metrics(response["answer"], reference),
            "latency_seconds": latency,
        }

    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
