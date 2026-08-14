# Quick Start Guide - Task 2

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
cd task2
pip install -r requirements.txt
```

### Step 2: Train a Model
```bash
# Train with BERT (recommended, best performance)
python train.py --embedding bert

# Or train with TF-IDF (faster, lower memory)
python train.py --embedding tfidf

# Or train with Word2Vec
python train.py --embedding word2vec
```

**What happens:**
- Loads/prepares dataset (creates sample if dataset not found)
- Preprocesses text (lowercase, stopwords, lemmatization)
- Creates embeddings
- Trains neural network
- Evaluates with ranking metrics
- Saves model and generates training curves

**Expected time:**
- BERT: 10-30 minutes (depending on CPU/GPU)
- TF-IDF: 2-5 minutes
- Word2Vec: 5-10 minutes

### Step 3: Launch Web App
```bash
streamlit run web_app/app.py
```

Open browser to: **http://localhost:8502**

## 📊 What You'll Get

### After Training:
- ✅ Trained model: `models/ranking_model_{embedding}.pth`
- ✅ Training curves: `visualizations/training_curves_{embedding}.png`
- ✅ Evaluation report: `reports/evaluation_results_{embedding}.txt`

### Evaluation Metrics:
- NDCG@1, NDCG@3, NDCG@5, NDCG@10
- MAP (Mean Average Precision)
- Precision@K, Recall@K, F1@K

### Web Interface:
- Natural language query input
- Real-time product ranking
- Relevance scores
- Configurable results count

## 🎯 Example Queries to Try

Once the web app is running, try:
- "wireless bluetooth headphones with noise cancellation"
- "laptop stand adjustable ergonomic"
- "phone case iphone 14 protective"
- "coffee maker automatic programmable"
- "yoga mat non slip thick"

## ⚙️ Configuration

Edit `config.yaml` to customize:
- Data splits (train/val/test ratios)
- Model hyperparameters (learning rate, batch size, epochs)
- Embedding dimensions
- Evaluation K values

## 📝 Notes

- **First run**: Models download automatically (~500MB for BERT)
- **Dataset**: If Amazon dataset not found, sample data is created automatically
- **GPU**: Automatically uses GPU if available, falls back to CPU
- **Memory**: BERT requires ~4GB RAM, TF-IDF/Word2Vec need ~2GB

## 🐛 Troubleshooting

**"Module not found"**
```bash
# Make sure you're in task2 directory
cd task2
# Install dependencies
pip install -r requirements.txt
```

**"Model not found" in web app**
- Train the model first: `python train.py --embedding bert`

**Out of memory**
- Use TF-IDF instead of BERT
- Reduce batch size in `config.yaml`

## 📚 Next Steps

1. Review evaluation results in `reports/`
2. Check training curves in `visualizations/`
3. Experiment with different embedding methods
4. Tune hyperparameters in `config.yaml`
5. Write technical report using results

---

**Ready to go!** Start with Step 1 above. 🎉

