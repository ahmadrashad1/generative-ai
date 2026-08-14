from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import plotly.express as px
from sklearn.manifold import TSNE
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer


def visualize_embeddings(embeddings: np.ndarray, labels: List[str], output_path: str) -> str:
    tsne = TSNE(n_components=2, metric="cosine", random_state=42)
    reduced = tsne.fit_transform(embeddings)
    fig = px.scatter(
        x=reduced[:, 0],
        y=reduced[:, 1],
        color=labels,
        labels={"x": "TSNE-1", "y": "TSNE-2"},
        title="Embedding Space",
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(output))
    return str(output)


def compute_retrieval_report(scores: np.ndarray) -> Dict[str, float]:
    return {
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "min_score": float(np.min(scores)),
        "std_score": float(np.std(scores)),
    }


def compute_text_quality_metrics(prediction: str, reference: str) -> Dict[str, float]:
    reference_tokens = [reference.split()]
    hypothesis_tokens = prediction.split()
    smoothing = SmoothingFunction().method1
    bleu = (
        sentence_bleu(reference_tokens, hypothesis_tokens, smoothing_function=smoothing)
        if reference.strip()
        else 0.0
    )
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rouge = scorer.score(reference, prediction) if reference.strip() else {}
    return {
        "bleu": float(bleu),
        "rouge1": float(rouge.get("rouge1").fmeasure if rouge else 0.0),
        "rougeL": float(rouge.get("rougeL").fmeasure if rouge else 0.0),
    }
