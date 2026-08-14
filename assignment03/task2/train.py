"""Main training script for semantic product ranking."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_loader import ShoppingQueriesDataset
from src.preprocessing import TextPreprocessor
from src.embeddings import TFIDFEmbedder, Word2VecEmbedder, BERTEmbedder
from src.model import SiameseBERTRanker, DenseRanker
from src.trainer import RankingTrainer, RankingDataset
from src.metrics import evaluate_ranking
from torch.utils.data import DataLoader


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def plot_training_curves(train_losses: list, val_losses: list, save_path: str):
    """Plot training and validation loss curves."""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train semantic product ranking model")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--embedding", choices=["tfidf", "word2vec", "bert"], default="bert",
                       help="Embedding method")
    parser.add_argument("--data-dir", default="data/shopping_queries_dataset",
                       help="Dataset directory")
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    print("=" * 60)
    print("Semantic Product Search and Ranking - Training")
    print("=" * 60)
    
    # Load and prepare data
    print("\n[1/6] Loading dataset...")
    dataset = ShoppingQueriesDataset(args.data_dir)
    df = dataset.prepare()
    print(f"Loaded {len(df)} query-product pairs")
    
    # Split data
    print("\n[2/6] Splitting dataset...")
    train_df, val_df, test_df = dataset.split(
        train_ratio=config['data']['train_split'],
        val_ratio=config['data']['val_split'],
        test_ratio=config['data']['test_split'],
        random_seed=config['data']['random_seed']
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Create embeddings
    print(f"\n[3/6] Creating {args.embedding.upper()} embeddings...")
    if args.embedding == "tfidf":
        embedder = TFIDFEmbedder(max_features=config['embeddings']['tfidf_max_features'])
        train_q_emb = embedder.fit_transform(train_df['query_processed'].tolist())
        train_p_emb = embedder.transform(train_df['product_processed'].tolist())
        val_q_emb = embedder.transform(val_df['query_processed'].tolist())
        val_p_emb = embedder.transform(val_df['product_processed'].tolist())
        test_q_emb = embedder.transform(test_df['query_processed'].tolist())
        test_p_emb = embedder.transform(test_df['product_processed'].tolist())
        embedding_dim = train_q_emb.shape[1]
        model_class = DenseRanker
        model_kwargs = {'input_dim': embedding_dim}
    elif args.embedding == "word2vec":
        embedder = Word2VecEmbedder(
            vector_size=config['embeddings']['word2vec_vector_size'],
            window=config['embeddings']['word2vec_window'],
            min_count=config['embeddings']['word2vec_min_count']
        )
        train_q_emb = embedder.fit_transform(train_df['query_processed'].tolist())
        train_p_emb = embedder.transform(train_df['product_processed'].tolist())
        val_q_emb = embedder.transform(val_df['query_processed'].tolist())
        val_p_emb = embedder.transform(val_df['product_processed'].tolist())
        test_q_emb = embedder.transform(test_df['query_processed'].tolist())
        test_p_emb = embedder.transform(test_df['product_processed'].tolist())
        embedding_dim = train_q_emb.shape[1]
        model_class = DenseRanker
        model_kwargs = {'input_dim': embedding_dim}
    else:  # bert
        embedder = BERTEmbedder(model_name=config['embeddings']['bert_model'])
        print("Encoding queries and products (this may take a while)...")
        train_q_emb = embedder.transform(train_df['query'].tolist())
        train_p_emb = embedder.transform(train_df['product_text'].tolist())
        val_q_emb = embedder.transform(val_df['query'].tolist())
        val_p_emb = embedder.transform(val_df['product_text'].tolist())
        test_q_emb = embedder.transform(test_df['query'].tolist())
        test_p_emb = embedder.transform(test_df['product_text'].tolist())
        embedding_dim = train_q_emb.shape[1]
        model_class = SiameseBERTRanker
        model_kwargs = {
            'embedding_dim': embedding_dim,
            'hidden_dim': config['model']['hidden_dim'],
            'dropout': config['model']['dropout']
        }
    
    print(f"Embedding dimension: {embedding_dim}")
    
    # Prepare labels (normalize to 0-1 range)
    train_labels = train_df['relevance_label'].values / 5.0
    val_labels = val_df['relevance_label'].values / 5.0
    test_labels = test_df['relevance_label'].values
    
    # Create datasets
    print("\n[4/6] Creating data loaders...")
    train_dataset = RankingDataset(train_q_emb, train_p_emb, train_labels)
    val_dataset = RankingDataset(val_q_emb, val_p_emb, val_labels)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['model']['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['model']['batch_size'],
        shuffle=False
    )
    
    # Create model
    print("\n[5/6] Initializing model...")
    model = model_class(**model_kwargs)
    print(f"Model: {model.__class__.__name__}")
    
    # Train
    trainer = RankingTrainer(
        model=model,
        learning_rate=config['model']['learning_rate']
    )
    
    model_save_path = Path("models") / f"ranking_model_{args.embedding}.pth"
    model_save_path.parent.mkdir(exist_ok=True)
    
    print("\n[6/6] Training model...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['model']['num_epochs'],
        early_stopping_patience=config['model']['early_stopping_patience'],
        model_save_path=model_save_path
    )

    # Save embedding artifacts so the web app can load exact vectorizers/models
    artifact_dir = model_save_path.parent
    try:
        if args.embedding == 'tfidf' and isinstance(embedder, TFIDFEmbedder):
            import pickle
            vec_path = artifact_dir / 'tfidf_vectorizer.pkl'
            with open(vec_path, 'wb') as vf:
                pickle.dump(embedder.vectorizer, vf)
            print(f"Saved TF-IDF vectorizer to {vec_path}")
        elif args.embedding == 'word2vec' and isinstance(embedder, Word2VecEmbedder):
            w2v_path = artifact_dir / 'word2vec.model'
            # gensim Word2Vec provides a save() method
            embedder.model.save(str(w2v_path))
            print(f"Saved Word2Vec model to {w2v_path}")
        else:
            # For BERT we don't persist SentenceTransformer itself here
            pass
    except Exception as e:
        print(f"Warning: failed to save embedding artifacts: {e}")
    
    # Plot training curves
    plot_path = Path("visualizations") / f"training_curves_{args.embedding}.png"
    plot_path.parent.mkdir(exist_ok=True)
    plot_training_curves(
        history['train_losses'],
        history['val_losses'],
        str(plot_path)
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_predictions = trainer.predict(test_q_emb, test_p_emb)
    
    # Group by query for ranking evaluation
    test_df_with_pred = test_df.copy()
    test_df_with_pred['prediction'] = test_predictions
    
    # Evaluate
    k_values = config['evaluation']['k_values']
    final_metrics = {}
    
    # Group by query
    query_groups = test_df_with_pred.groupby('query')
    all_ndcg = {k: [] for k in k_values}
    all_precision = {k: [] for k in k_values}
    all_recall = {k: [] for k in k_values}
    all_f1 = {k: [] for k in k_values}
    all_map = []
    
    for query, query_df in query_groups:
        preds = query_df['prediction'].values
        labels = query_df['relevance_label'].values
        
        metrics = evaluate_ranking(preds, labels, k_values=k_values, threshold=3.0)
        
        for k in k_values:
            all_ndcg[k].append(metrics[f'ndcg@{k}'])
            all_precision[k].append(metrics[f'precision@{k}'])
            all_recall[k].append(metrics[f'recall@{k}'])
            all_f1[k].append(metrics[f'f1@{k}'])
        all_map.append(metrics['map'])
    
    # Average metrics
    for k in k_values:
        final_metrics[f'ndcg@{k}'] = np.mean(all_ndcg[k])
        final_metrics[f'precision@{k}'] = np.mean(all_precision[k])
        final_metrics[f'recall@{k}'] = np.mean(all_recall[k])
        final_metrics[f'f1@{k}'] = np.mean(all_f1[k])
    final_metrics['map'] = np.mean(all_map)
    
    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    for metric, value in final_metrics.items():
        print(f"{metric:20s}: {value:.4f}")
    
    # Save results
    results_path = Path("reports") / f"evaluation_results_{args.embedding}.txt"
    results_path.parent.mkdir(exist_ok=True)
    with open(results_path, 'w') as f:
        f.write("Evaluation Results\n")
        f.write("=" * 60 + "\n")
        for metric, value in final_metrics.items():
            f.write(f"{metric:20s}: {value:.4f}\n")
    
    print(f"\nResults saved to {results_path}")
    print(f"Model saved to {model_save_path}")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

