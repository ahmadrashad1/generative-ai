"""Deep learning models for semantic product ranking."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SiameseBERTRanker(nn.Module):
    """Siamese network with BERT embeddings for product ranking."""
    
    def __init__(
        self,
        embedding_dim: int = 384,
        hidden_dim: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Shared layers for both query and product
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim // 2, 1)
        
    def forward(self, query_emb: Tensor, product_emb: Tensor) -> Tensor:
        """Forward pass."""
        # Process query
        q = F.relu(self.fc1(query_emb))
        q = self.dropout(q)
        q = F.relu(self.fc2(q))
        q = self.dropout(q)
        
        # Process product
        p = F.relu(self.fc1(product_emb))
        p = self.dropout(p)
        p = F.relu(self.fc2(p))
        p = self.dropout(p)
        
        # Combine query and product
        combined = q * p  # Element-wise multiplication
        score = self.fc_out(combined)
        
        return score.squeeze(-1)


class CosineSimilarityRanker(nn.Module):
    """Simple cosine similarity based ranker."""
    
    def __init__(self, embedding_dim: int = 384):
        super().__init__()
        self.embedding_dim = embedding_dim
        
    def forward(self, query_emb: Tensor, product_emb: Tensor) -> Tensor:
        """Compute cosine similarity."""
        # Normalize embeddings
        query_norm = F.normalize(query_emb, p=2, dim=1)
        product_norm = F.normalize(product_emb, p=2, dim=1)
        
        # Cosine similarity
        similarity = (query_norm * product_norm).sum(dim=1)
        return similarity


class DenseRanker(nn.Module):
    """Dense neural network ranker for non-BERT embeddings."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] = [256, 128, 64],
        dropout: float = 0.3
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim * 2  # Concatenated query + product
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)
        
    def forward(self, query_emb: Tensor, product_emb: Tensor) -> Tensor:
        """Forward pass."""
        # Concatenate query and product embeddings
        combined = torch.cat([query_emb, product_emb], dim=1)
        score = self.network(combined)
        return score.squeeze(-1)

