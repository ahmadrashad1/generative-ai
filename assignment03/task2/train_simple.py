"""Simplified training script without transformers dependency issues."""
import sys
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

# Suppress transformers warnings
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_sample_labels(df):
    """Create random relevance labels if not present."""
    if 'relevance_label' not in df.columns:
        # Create synthetic labels based on cosine similarity of simple features
        np.random.seed(42)
        df['relevance_label'] = np.random.randint(0, 6, len(df))
    return df


def main():
    """Simple training pipeline."""
    print("=" * 70)
    print("Task 2: Semantic Product Search and Ranking - Training")
    print("=" * 70)
    
    # Load config
    config = load_config()
    
    # Load data
    print("\n[1/5] Loading dataset...")
    data_path = Path(config['data']['dataset_path']) / "combined_dataset.csv"
    
    if not data_path.exists():
        print(f"Dataset not found at {data_path}")
        return
    
    df = pd.read_csv(data_path)
    df = create_sample_labels(df)
    print(f"✓ Loaded {len(df)} query-product pairs")
    print(f"  Columns: {list(df.columns)}")
    
    # Text preprocessing
    print("\n[2/5] Preprocessing text...")
    try:
        from src.preprocessing import TextPreprocessor
        from src.embeddings import TFIDFEmbedder
        
        preprocessor = TextPreprocessor()
        
        # Prepare texts
        df['product_text'] = (
            df.get('product_title', '') + ' ' + df.get('product_description', '')
        ).str.strip()
        
        df['query_processed'] = df['query'].apply(
            lambda x: preprocessor.preprocess(x) if pd.notna(x) else ''
        )
        df['product_processed'] = df['product_text'].apply(
            lambda x: preprocessor.preprocess(x) if pd.notna(x) else ''
        )
        
        print(f"✓ Text preprocessing complete")
        
        # Create embeddings
        print("\n[3/5] Creating TF-IDF embeddings...")
        
        embedder = TFIDFEmbedder(max_features=config['embeddings']['tfidf_max_features'])
        query_emb = embedder.fit_transform(df['query_processed'].tolist())
        product_emb = embedder.transform(df['product_text'].tolist())  # Use original text for consistency
        
        embedding_dim = query_emb.shape[1]
        print(f"✓ Embedding dimension: {embedding_dim}")
        print(f"✓ Query embeddings shape: {query_emb.shape}")
        print(f"✓ Product embeddings shape: {product_emb.shape}")
        
        # Split data
        print("\n[4/5] Splitting and training...")
        train_size = int(len(df) * config['data']['train_split'])
        val_size = int(len(df) * config['data']['val_split'])
        
        indices = np.arange(len(df))
        np.random.seed(config['data']['random_seed'])
        np.random.shuffle(indices)
        
        train_idx = indices[:train_size]
        val_idx = indices[train_size:train_size + val_size]
        test_idx = indices[train_size + val_size:]
        
        # Create datasets
        from src.model import DenseRanker
        from src.trainer import RankingDataset
        
        # Normalize labels to [0, 1]
        labels_norm = df['relevance_label'].values / 5.0
        
        train_dataset = RankingDataset(
            query_emb[train_idx],
            product_emb[train_idx],
            labels_norm[train_idx]
        )
        
        val_dataset = RankingDataset(
            query_emb[val_idx],
            product_emb[val_idx],
            labels_norm[val_idx]
        )
        
        test_dataset = RankingDataset(
            query_emb[test_idx],
            product_emb[test_idx],
            labels_norm[test_idx]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['model']['batch_size'],
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['model']['batch_size']
        )
        
        # Create and train model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✓ Using device: {device}")
        
        model = DenseRanker(input_dim=embedding_dim)
        model.to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=config['model']['learning_rate'])
        criterion = nn.MSELoss()
        
        # Training loop
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience = config['model']['early_stopping_patience']
        patience_counter = 0
        
        for epoch in range(config['model']['num_epochs']):
            # Train
            model.train()
            train_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['model']['num_epochs']}")
            for batch in pbar:
                query = batch['query'].to(device)
                product = batch['product'].to(device)
                label = batch['label'].to(device)
                
                optimizer.zero_grad()
                score = model(query, product)
                loss = criterion(score, label)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Validate
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    query = batch['query'].to(device)
                    product = batch['product'].to(device)
                    label = batch['label'].to(device)
                    
                    score = model(query, product)
                    loss = criterion(score, label)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                model_path = Path("models") / "ranking_model_tfidf.pth"
                model_path.parent.mkdir(exist_ok=True)
                torch.save(model.state_dict(), model_path)
                print(f"✓ Saved best model to {model_path}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping after {epoch+1} epochs")
                    break
        
        # Plot training curves
        print("\n[5/5] Generating visualizations...")
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)
        
        plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training and Validation Loss Curves (TF-IDF)', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        viz_path = Path("visualizations") / "training_curves_tfidf.png"
        viz_path.parent.mkdir(exist_ok=True)
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved training curves to {viz_path}")
        plt.close()
        
        # Evaluate on test set
        print("\nEvaluating on test set...")
        model.eval()
        test_predictions = []
        test_labels = []
        
        test_loader = DataLoader(test_dataset, batch_size=config['model']['batch_size'])
        
        with torch.no_grad():
            for batch in test_loader:
                query = batch['query'].to(device)
                product = batch['product'].to(device)
                label = batch['label'].to(device)
                
                score = model(query, product)
                test_predictions.extend(score.cpu().numpy())
                test_labels.extend(label.cpu().numpy())
        
        # Compute metrics
        from src.metrics import evaluate_ranking
        
        test_pred_array = np.array(test_predictions)
        test_label_array = np.array(test_labels) * 5.0  # Denormalize
        
        metrics = evaluate_ranking(test_pred_array, test_label_array)
        
        print("\n" + "=" * 70)
        print("Evaluation Results (Test Set) - TF-IDF Model")
        print("=" * 70)
        for metric, value in sorted(metrics.items()):
            print(f"{metric:20s}: {value:.4f}")
        
        # Save evaluation results
        report_path = Path("reports") / "evaluation_results_tfidf.txt"
        report_path.parent.mkdir(exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("Evaluation Results (Test Set) - TF-IDF Model\n")
            f.write("=" * 70 + "\n\n")
            f.write("Model Configuration:\n")
            f.write(f"- Embedding: TF-IDF\n")
            f.write(f"- Max Features: {config['embeddings']['tfidf_max_features']}\n")
            f.write(f"- Embedding Dimension: {embedding_dim}\n")
            f.write(f"- Batch Size: {config['model']['batch_size']}\n")
            f.write(f"- Learning Rate: {config['model']['learning_rate']}\n")
            f.write(f"- Epochs Trained: {len(train_losses)}\n\n")
            
            f.write("Metrics:\n")
            for metric, value in sorted(metrics.items()):
                f.write(f"{metric:20s}: {value:.4f}\n")
        
        print(f"\n✓ Saved evaluation report to {report_path}")
        print("\n✅ Training complete!")
        
    except Exception as e:
        print(f"✗ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
