"""Ranking evaluation metrics."""
from __future__ import annotations

from typing import List

import numpy as np


def dcg_at_k(relevances: List[float], k: int) -> float:
    """Compute DCG at rank k."""
    relevances = np.array(relevances[:k])
    if len(relevances) == 0:
        return 0.0
    gains = (2 ** relevances) - 1
    discounts = np.log2(np.arange(len(relevances)) + 2)
    return np.sum(gains / discounts)


def ndcg_at_k(relevances: List[float], k: int) -> float:
    """Compute NDCG at rank k."""
    dcg = dcg_at_k(relevances, k)
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal_relevances, k)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def precision_at_k(relevances: List[float], k: int, threshold: float = 3.0) -> float:
    """Compute Precision@K."""
    relevances = relevances[:k]
    if len(relevances) == 0:
        return 0.0
    relevant = sum(1 for r in relevances if r >= threshold)
    return relevant / len(relevances)


def recall_at_k(relevances: List[float], k: int, total_relevant: int, threshold: float = 3.0) -> float:
    """Compute Recall@K."""
    if total_relevant == 0:
        return 0.0
    relevances = relevances[:k]
    relevant = sum(1 for r in relevances if r >= threshold)
    return relevant / total_relevant


def f1_at_k(relevances: List[float], k: int, total_relevant: int, threshold: float = 3.0) -> float:
    """Compute F1@K."""
    prec = precision_at_k(relevances, k, threshold)
    rec = recall_at_k(relevances, k, total_relevant, threshold)
    if prec + rec == 0:
        return 0.0
    return 2 * (prec * rec) / (prec + rec)


def mean_average_precision(relevances_list: List[List[float]], threshold: float = 3.0) -> float:
    """Compute Mean Average Precision (MAP)."""
    aps = []
    for relevances in relevances_list:
        relevant_positions = [i for i, r in enumerate(relevances) if r >= threshold]
        if len(relevant_positions) == 0:
            aps.append(0.0)
            continue
        
        precisions = []
        for i, pos in enumerate(relevant_positions):
            prec = (i + 1) / (pos + 1)
            precisions.append(prec)
        
        if precisions:
            aps.append(np.mean(precisions))
        else:
            aps.append(0.0)
    
    return np.mean(aps) if aps else 0.0


def evaluate_ranking(
    predictions: np.ndarray,
    labels: np.ndarray,
    k_values: List[int] = [1, 3, 5, 10],
    threshold: float = 3.0
) -> dict:
    """Evaluate ranking performance."""
    # Sort by predictions (descending)
    sorted_indices = np.argsort(predictions)[::-1]
    sorted_labels = labels[sorted_indices]
    
    results = {}
    
    # NDCG@K
    for k in k_values:
        results[f'ndcg@{k}'] = ndcg_at_k(sorted_labels.tolist(), k)
    
    # Precision@K
    for k in k_values:
        results[f'precision@{k}'] = precision_at_k(sorted_labels.tolist(), k, threshold)
    
    # Recall@K
    total_relevant = sum(1 for l in labels if l >= threshold)
    for k in k_values:
        results[f'recall@{k}'] = recall_at_k(sorted_labels.tolist(), k, total_relevant, threshold)
    
    # F1@K
    for k in k_values:
        results[f'f1@{k}'] = f1_at_k(sorted_labels.tolist(), k, total_relevant, threshold)
    
    # MAP
    results['map'] = mean_average_precision([sorted_labels.tolist()], threshold)
    
    return results


def evaluate_ranking_batch(
    query_predictions: dict,  # {query: {product_id: prediction_score}}
    query_labels: dict,  # {query: {product_id: label}}
    k_values: List[int] = [1, 3, 5, 10],
    threshold: float = 3.0
) -> dict:
    """Evaluate ranking for multiple queries."""
    all_results = {f'ndcg@{k}': [] for k in k_values}
    all_results.update({f'precision@{k}': [] for k in k_values})
    all_results.update({f'recall@{k}': [] for k in k_values})
    all_results.update({f'f1@{k}': [] for k in k_values})
    all_results['map'] = []
    
    for query in query_predictions:
        if query not in query_labels:
            continue
        
        preds = query_predictions[query]
        labels = query_labels[query]
        
        # Sort by predictions
        sorted_items = sorted(preds.items(), key=lambda x: x[1], reverse=True)
        sorted_labels_list = [labels.get(pid, 0) for pid, _ in sorted_items]
        
        # Compute metrics
        for k in k_values:
            all_results[f'ndcg@{k}'].append(ndcg_at_k(sorted_labels_list, k))
            all_results[f'precision@{k}'].append(
                precision_at_k(sorted_labels_list, k, threshold)
            )
        
        total_relevant = sum(1 for l in labels.values() if l >= threshold)
        for k in k_values:
            all_results[f'recall@{k}'].append(
                recall_at_k(sorted_labels_list, k, total_relevant, threshold)
            )
            all_results[f'f1@{k}'].append(
                f1_at_k(sorted_labels_list, k, total_relevant, threshold)
            )
        
        all_results['map'].append(
            mean_average_precision([sorted_labels_list], threshold)
        )
    
    # Average across queries
    final_results = {}
    for key, values in all_results.items():
        final_results[key] = np.mean(values) if values else 0.0
    
    return final_results

