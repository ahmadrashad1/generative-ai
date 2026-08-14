"""Training utilities for ranking models."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .model import SiameseBERTRanker, DenseRanker


class RankingDataset(Dataset):
    """Dataset for query-product pairs."""
    
    def __init__(
        self,
        queries: np.ndarray,
        products: np.ndarray,
        labels: Optional[np.ndarray] = None
    ):
        self.queries = torch.FloatTensor(queries)
        self.products = torch.FloatTensor(products)
        self.labels = torch.FloatTensor(labels) if labels is not None else None
        
    def __len__(self) -> int:
        return len(self.queries)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            'query': self.queries[idx],
            'product': self.products[idx]
        }
        if self.labels is not None:
            item['label'] = self.labels[idx]
        return item


class RankingTrainer:
    """Trainer for ranking models."""
    
    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        learning_rate: float = 0.0001
    ):
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        
    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        for batch in pbar:
            query = batch['query'].to(self.device)
            product = batch['product'].to(self.device)
            label = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            score = self.model(query, product)
            loss = self.criterion(score, label)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, dataloader: DataLoader) -> float:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                query = batch['query'].to(self.device)
                product = batch['product'].to(self.device)
                label = batch['label'].to(self.device)
                
                score = self.model(query, product)
                loss = self.criterion(score, label)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        return avg_loss
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 10,
        early_stopping_patience: int = 3,
        model_save_path: Optional[Path] = None
    ) -> Dict[str, List[float]]:
        """Train model with early stopping."""
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader, epoch)
            val_loss = self.validate(val_loader)
            
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if model_save_path:
                    torch.save(self.model.state_dict(), model_save_path)
                    print(f"  Saved best model (val_loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def predict(self, query_emb: np.ndarray, product_emb: np.ndarray) -> np.ndarray:
        """Predict relevance scores."""
        self.model.eval()
        
        query_tensor = torch.FloatTensor(query_emb).to(self.device)
        product_tensor = torch.FloatTensor(product_emb).to(self.device)
        
        with torch.no_grad():
            scores = self.model(query_tensor, product_tensor)
        
        return scores.cpu().numpy()

