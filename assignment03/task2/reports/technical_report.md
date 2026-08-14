# Technical Report — Task 2: Semantic Product Search and Ranking

## Overview
This document summarizes the implementation, training, evaluation, and deployment details for the semantic product search and ranking system (Task 2).

## Components
- Data loader: `task2/src/data_loader.py` (loads dataset, combines title + description)
- Preprocessing: `task2/src/preprocessing.py` (lowercasing, stopword removal, lemmatization, special char removal)
- Embeddings: `task2/src/embeddings.py` (TF-IDF, Word2Vec, BERT via SentenceTransformers)
- Models: `task2/src/model.py` (Siamese BERT Ranker, DenseRanker for TF-IDF/Word2Vec)
- Trainer: `task2/src/trainer.py` (training loop, early stopping, prediction API)
- Web app: `task2/web_app/app.py` (Streamlit UI for interactive querying)

## Dataset
- Location: `task2/data/shopping_queries_dataset/combined_dataset.csv` (sample created when full dataset not available)
- Split: 70% train, 15% val, 15% test (controlled by `task2/config.yaml`)

## Preprocessing
- Lowercase conversion
- Remove stop words (NLTK)
- Lemmatization (NLTK WordNet)
- Remove special characters
- Minimum token length filter

## Embedding Methods
- TF-IDF: `sklearn.feature_extraction.text.TfidfVectorizer` (saved to `models/tfidf_vectorizer.pkl` after training)
- Word2Vec: `gensim.models.Word2Vec` (saved to `models/word2vec.model`)
- BERT: `sentence-transformers/all-MiniLM-L6-v2` (lazy-loaded; can be used if model weights are available)

## Model Architectures
- DenseRanker: concatenates query and product embeddings and passes through dense layers (used for TF-IDF and Word2Vec)
- SiameseBERTRanker: shared MLP applied to both BERT query/product encodings, combined by element-wise multiplication and scored with an output layer

## Training
- Training script: `task2/train.py` (CLI: `--embedding {tfidf,word2vec,bert}`)
- Saved model checkpoints: `models/ranking_model_tfidf.pth`, `models/ranking_model_word2vec.pth`
- Embedding artifacts saved alongside models:
  - `models/tfidf_vectorizer.pkl`
  - `models/word2vec.model`

### How artifacts are saved
- After training, `train.py` now persists the TF-IDF `vectorizer` via `pickle` and Word2Vec model via `gensim`'s `save()` API. The Streamlit app loads those artifacts for exact inference compatibility.

## Evaluation
Evaluation metrics are stored in `task2/reports/` for each embedding method. Selected results from training runs on the sample dataset:

### TF-IDF model (from `reports/evaluation_results_tfidf.txt`)
```
Embedding Dimension: 93
Epochs Trained: 10
ndcg@1: 1.0000
precision@1: 1.0000
recall@1: 0.6429
f1@1: 0.7333
map: 1.0000
(Other metrics saved in file)
```

### Word2Vec model (from `reports/evaluation_results_word2vec.txt`)
```
ndcg@1: 1.0000
precision@1: 1.0000
recall@1: 0.6429
f1@1: 0.7333
map: 1.0000
(Other metrics saved in file)
```

> Note: These numbers were produced on a small sample dataset used for development; for production evaluation use the full Amazon Shopping Queries Dataset.

## Deployment / Web App
- Streamlit app entry: `task2/web_app/app.py`
- The app prefers to load saved embedding artifacts from `models/`:
  - `models/tfidf_vectorizer.pkl`
  - `models/word2vec.model`
- If artifacts are missing, the app will fit the respective embedder on the product catalog (slower and may produce different embedding dims).

### Running locally
From `task2/`:

```powershell
cd d:\semester7\gen_ai\assignment03\task2
streamlit run web_app/app.py
```

In the sidebar: click `Load Model`, choose `tfidf` or `word2vec`, enter a query and click `Search`.

## Limitations and Next Steps
- Current saved models/artifacts were trained on a small sampled dataset. Replace `data/shopping_queries_dataset` with the full dataset for robust evaluation.
- Checkpoint/architecture mismatches were handled by loading only matching parameter shapes; to avoid quality loss, always load models with the exact architecture and embedding dimensions (embedding artifacts help but consistent model configs are recommended).
- BERT-based training is supported but may require GPU and downloading large transformer weights; the code is ready but was not fully trained in this run.

## Reproducibility
- Requirements: see `task2/requirements.txt` and repository `requirements.txt`.
- Key commands:
  - Train TF-IDF: `python train.py --embedding tfidf`
  - Train Word2Vec: `python train.py --embedding word2vec`
  - Train BERT: `python train.py --embedding bert` (longer)
  - Start app: `streamlit run web_app/app.py`

## Files of interest
- Code: `task2/src/`.
- Models: `task2/models/`.
- Visualizations: `task2/visualizations/`.
- Reports: `task2/reports/technical_report.md` (this file) and evaluation text files.

---
Generated automatically. For a longer LNCS-style report, I can export this content to `report.tex` and include plots and tables on request.
