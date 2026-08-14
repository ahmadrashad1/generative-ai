@echo off
REM Training script for all embedding methods

echo Training Semantic Product Ranking Models
echo ========================================

REM Train with BERT
echo Training with BERT embeddings...
python train.py --embedding bert

REM Train with TF-IDF
echo Training with TF-IDF embeddings...
python train.py --embedding tfidf

REM Train with Word2Vec
echo Training with Word2Vec embeddings...
python train.py --embedding word2vec

echo All models trained successfully!
pause

