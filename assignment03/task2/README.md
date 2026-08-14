# Task 2: Semantic Product Search and Ranking

A deep learning-based semantic product search system that understands natural language queries and ranks products by relevance using multiple embedding methods (TF-IDF, Word2Vec, BERT).

## Features

- **Multiple Embedding Methods**: TF-IDF, Word2Vec, and BERT-based embeddings
- **Deep Learning Models**: Siamese networks for BERT, Dense networks for other embeddings
- **Comprehensive Evaluation**: NDCG, MAP, Precision@K, Recall@K, F1@K metrics
- **Web Interface**: Streamlit-based interactive search application
- **Training Visualization**: Automatic generation of training/validation loss curves

## Project Structure

```
task2/
├── src/                    # Source code
│   ├── data_loader.py      # Dataset loading and preparation
│   ├── preprocessing.py    # Text preprocessing pipeline
│   ├── embeddings.py       # TF-IDF, Word2Vec, BERT embedders
│   ├── model.py            # Neural network architectures
│   ├── trainer.py          # Training utilities
│   └── metrics.py          # Ranking evaluation metrics
├── data/                    # Dataset directory
├── models/                  # Trained model checkpoints
├── visualizations/          # Training curves and plots
├── reports/                 # Evaluation reports
├── web_app/                 # Streamlit web application
├── train.py                 # Main training script
├── config.yaml             # Configuration file
└── requirements.txt        # Python dependencies
```

## Installation

1. **Install dependencies:**
```bash
cd task2
pip install -r requirements.txt
```

2. **Download NLTK data** (automatically downloaded on first run):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Dataset

The system uses the Amazon Shopping Queries Dataset. If the dataset is not available, the system will create a sample dataset for demonstration.

**To use the real dataset:**
1. Download from: https://github.com/amazon-science/esci-data/tree/main/shopping_queries_dataset
2. Place files in `task2/data/shopping_queries_dataset/`

## Usage

### 1. Training

Train a model with different embedding methods:

```bash
# Train with BERT embeddings (recommended)
python train.py --embedding bert

# Train with TF-IDF embeddings
python train.py --embedding tfidf

# Train with Word2Vec embeddings
python train.py --embedding word2vec
```

**Training Process:**
- Loads and preprocesses the dataset
- Splits into train/val/test (70/15/15)
- Creates embeddings using selected method
- Trains neural network with early stopping
- Evaluates on test set with ranking metrics
- Saves model and generates training curves

**Output:**
- Model checkpoint: `models/ranking_model_{embedding}.pth`
- Training curves: `visualizations/training_curves_{embedding}.png`
- Evaluation report: `reports/evaluation_results_{embedding}.txt`

### 2. Web Application

Launch the interactive web interface:

```bash
streamlit run web_app/app.py
```

Then open your browser to `http://localhost:8502`

**Features:**
- Natural language query input
- Real-time product ranking
- Multiple embedding method support
- Configurable number of results
- Relevance scores and original labels

### 3. Evaluation Metrics

The system evaluates using standard ranking metrics:

- **NDCG@K**: Normalized Discounted Cumulative Gain
- **MAP**: Mean Average Precision
- **Precision@K**: Precision at rank K
- **Recall@K**: Recall at rank K
- **F1@K**: F1 score at rank K

Results are printed to console and saved to `reports/evaluation_results_{embedding}.txt`

## Model Architectures

### Siamese BERT Ranker
- Uses BERT embeddings (384-dim from all-MiniLM-L6-v2)
- Siamese network with shared layers
- Element-wise multiplication for query-product interaction
- Output: Relevance score

### Dense Ranker
- For TF-IDF and Word2Vec embeddings
- Concatenates query and product embeddings
- Multi-layer dense network
- Output: Relevance score

## Configuration

Edit `config.yaml` to customize:

- **Data splits**: Train/val/test ratios
- **Preprocessing**: Lowercase, stopwords, lemmatization
- **Embedding parameters**: Dimensions, window sizes, etc.
- **Model hyperparameters**: Learning rate, batch size, epochs
- **Evaluation**: K values for metrics

## Example Results

After training, you'll see output like:

```
Evaluation Results
============================================================
ndcg@1              : 0.8234
ndcg@3              : 0.8567
ndcg@5              : 0.8721
ndcg@10             : 0.8892
precision@1         : 0.8123
precision@3         : 0.7456
precision@5         : 0.7123
precision@10        : 0.6789
recall@1            : 0.2345
recall@3            : 0.4567
recall@5            : 0.6234
recall@10           : 0.7890
f1@1                : 0.3621
f1@3                : 0.5678
f1@5                : 0.6543
f1@10               : 0.7234
map                 : 0.7123
```

## Technical Report

A detailed technical report should include:

1. **Model Architecture**: Design choices and rationale
2. **Training Strategy**: Preprocessing, hyperparameters, optimization
3. **Evaluation Methodology**: Metrics, experimental setup
4. **Results**: Performance tables, training curves
5. **Challenges**: Issues encountered and solutions

## Troubleshooting

### "Model not found" error
- Train the model first using `python train.py --embedding bert`

### "Dataset not found" error
- Place dataset files in `data/shopping_queries_dataset/` or the system will use sample data

### Memory issues
- Reduce batch size in `config.yaml`
- Use smaller embedding dimensions
- Process data in smaller chunks

### Slow training
- Use GPU if available (automatically detected)
- Reduce number of epochs
- Use smaller models (e.g., TF-IDF instead of BERT)

## Future Improvements

- [ ] Support for larger datasets with batching
- [ ] Multi-task learning for query understanding
- [ ] Attention mechanisms for better relevance modeling
- [ ] Real-time model updates
- [ ] A/B testing framework
- [ ] User feedback integration

## License

This implementation is for educational purposes as part of the assignment.

