"""Text preprocessing utilities."""
from __future__ import annotations

import re
import string
from typing import List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

class TextPreprocessor:
    """Text preprocessing pipeline."""
    
    def __init__(
        self,
        lowercase: bool = True,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        remove_special_chars: bool = True,
        min_word_length: int = 2
    ):
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.remove_special_chars = remove_special_chars
        self.min_word_length = min_word_length
        
        self.stop_words = set(stopwords.words('english')) if remove_stopwords else set()
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None
        
    def preprocess(self, text: str) -> str:
        """Apply full preprocessing pipeline."""
        if not isinstance(text, str):
            text = str(text)
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove special characters
        if self.remove_special_chars:
            text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
            text = re.sub(r'\s+', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Filter and process tokens
        processed_tokens = []
        for token in tokens:
            # Remove short words
            if len(token) < self.min_word_length:
                continue
            
            # Remove stopwords
            if self.remove_stopwords and token in self.stop_words:
                continue
            
            # Lemmatize
            if self.lemmatize and self.lemmatizer:
                token = self.lemmatizer.lemmatize(token)
            
            processed_tokens.append(token)
        
        return ' '.join(processed_tokens)
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Preprocess a batch of texts."""
        return [self.preprocess(text) for text in texts]

