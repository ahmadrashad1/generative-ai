"""Multiple embedding methods for text representation."""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

from .preprocessing import TextPreprocessor


class TFIDFEmbedder:
    """TF-IDF based embeddings."""
    
    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.vectorizer: Optional[TfidfVectorizer] = None
        
    def fit(self, texts: List[str]) -> None:
        """Fit TF-IDF vectorizer on texts."""
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        self.vectorizer.fit(texts)
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts to TF-IDF vectors."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        return self.vectorizer.transform(texts).toarray()
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(texts)
        return self.transform(texts)


class Word2VecEmbedder:
    """Word2Vec based embeddings."""
    
    def __init__(
        self,
        vector_size: int = 300,
        window: int = 5,
        min_count: int = 2,
        workers: int = 4
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.model: Optional[Word2Vec] = None
        self.preprocessor = TextPreprocessor()
        
    def fit(self, texts: List[str]) -> None:
        """Train Word2Vec model on texts."""
        # Preprocess and tokenize
        tokenized_texts = [
            self.preprocessor.preprocess(text).split()
            for text in texts
        ]
        
        self.model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=0  # CBOW
        )
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts to Word2Vec vectors."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        embeddings = []
        for text in texts:
            tokens = self.preprocessor.preprocess(text).split()
            if not tokens:
                embeddings.append(np.zeros(self.vector_size))
                continue
            
            # Average word vectors
            word_vectors = [
                self.model.wv[token]
                for token in tokens
                if token in self.model.wv
            ]
            
            if word_vectors:
                embeddings.append(np.mean(word_vectors, axis=0))
            else:
                embeddings.append(np.zeros(self.vector_size))
        
        return np.array(embeddings)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(texts)
        return self.transform(texts)


class BERTEmbedder:
    """BERT-based embeddings using Sentence Transformers."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: Optional[object] = None
        
    def fit(self, texts: List[str] = None) -> None:
        """Load BERT model (no training needed for pretrained)."""
        # Lazy import to avoid heavy dependency when not using BERT
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.model_name)
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts to BERT embeddings."""
        if self.model is None:
            self.fit()
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit()
        return self.transform(texts)

