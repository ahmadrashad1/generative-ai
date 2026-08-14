"""Data loading and preprocessing for product search."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .preprocessing import TextPreprocessor


class ShoppingQueriesDataset:
    """Load and prepare Amazon Shopping Queries Dataset."""
    
    def __init__(self, data_dir: str | Path, preprocessor: Optional[TextPreprocessor] = None):
        self.data_dir = Path(data_dir)
        self.preprocessor = preprocessor or TextPreprocessor()
        self.df: Optional[pd.DataFrame] = None
        
    def load(self) -> pd.DataFrame:
        """Load dataset from directory."""
        # Try to find CSV files or JSON files
        csv_files = list(self.data_dir.glob("*.csv"))
        json_files = list(self.data_dir.glob("*.json"))
        
        if csv_files:
            self.df = pd.read_csv(csv_files[0])
        elif json_files:
            # Try to load JSON
            with open(json_files[0], 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.df = pd.DataFrame(data)
        else:
            # Create sample dataset structure if files don't exist
            self.df = self._create_sample_dataset()
            
        return self.df
    
    def _create_sample_dataset(self) -> pd.DataFrame:
        """Create a sample dataset structure for testing."""
        sample_data = {
            'query': [
                'wireless bluetooth headphones',
                'laptop stand adjustable',
                'phone case iphone 14',
                'coffee maker automatic',
                'yoga mat non slip',
            ] * 20,
            'product_title': [
                'Sony WH-1000XM4 Wireless Noise Cancelling Headphones',
                'Rain Design mStand Laptop Stand',
                'Spigen Ultra Hybrid Case for iPhone 14',
                'Keurig K-Elite Single-Serve Coffee Maker',
                'Gaiam Essentials Thick Yoga Mat',
            ] * 20,
            'product_description': [
                'Premium noise cancelling headphones with 30-hour battery life',
                'Ergonomic aluminum stand for MacBook and laptops',
                'Crystal clear case with military-grade protection',
                'Brew multiple cup sizes with strong brew option',
                'Extra thick exercise mat with carrying strap',
            ] * 20,
            'relevance_label': [4, 5, 4, 3, 4] * 20,
        }
        return pd.DataFrame(sample_data)
    
    def prepare(self) -> pd.DataFrame:
        """Prepare dataset by combining title and description."""
        if self.df is None:
            self.load()
            
        # Combine product title and description
        self.df['product_text'] = (
            self.df['product_title'].fillna('') + ' ' + 
            self.df['product_description'].fillna('')
        ).str.strip()
        
        # Preprocess
        self.df['query_processed'] = self.df['query'].apply(self.preprocessor.preprocess)
        self.df['product_processed'] = self.df['product_text'].apply(self.preprocessor.preprocess)
        
        return self.df
    
    def split(
        self, 
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset into train, validation, and test sets."""
        if self.df is None:
            self.prepare()
            
        df = self.df.copy()
        df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
        
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        train_df = df[:train_end]
        val_df = df[train_end:val_end]
        test_df = df[val_end:]
        
        return train_df, val_df, test_df

