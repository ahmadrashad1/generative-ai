"""Streamlit web application for semantic product search."""
import sys
from pathlib import Path

import streamlit as st
import subprocess
import pandas as pd
import numpy as np
import torch

# Add parent directories to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_loader import ShoppingQueriesDataset
from src.preprocessing import TextPreprocessor
from src.embeddings import BERTEmbedder, TFIDFEmbedder, Word2VecEmbedder
import time
import pickle
from gensim.models import Word2Vec
from src.model import SiameseBERTRanker, DenseRanker
from src.trainer import RankingTrainer


@st.cache_resource
def load_model_and_data(embedding_type: str = "bert"):
    """Load trained model and product catalog."""
    # Load product catalog
    data_dir = Path("data/shopping_queries_dataset")
    dataset = ShoppingQueriesDataset(data_dir)
    df = dataset.prepare()
    
    # Load embeddings (prefer saved artifacts)
    if embedding_type == "bert":
        embedder = BERTEmbedder()
        embedder.fit()
    elif embedding_type == "tfidf":
        embedder = TFIDFEmbedder()
        vec_path = Path("models") / "tfidf_vectorizer.pkl"
        if vec_path.exists():
            try:
                with open(vec_path, 'rb') as vf:
                    embedder.vectorizer = pickle.load(vf)
            except Exception:
                # Fallback to fitting if load fails
                embedder.fit(df['product_processed'].tolist())
        else:
            embedder.fit(df['product_processed'].tolist())
    else:  # word2vec
        embedder = Word2VecEmbedder()
        w2v_path = Path("models") / "word2vec.model"
        if w2v_path.exists():
            try:
                embedder.model = Word2Vec.load(str(w2v_path))
            except Exception:
                embedder.fit(df['product_processed'].tolist())
        else:
            embedder.fit(df['product_processed'].tolist())
    
    # Load model
    model_path = Path("models") / f"ranking_model_{embedding_type}.pth"

    # If requested BERT ranker is not trained, fallback to TF-IDF (or Word2Vec)
    if not model_path.exists():
        if embedding_type == "bert":
            st.warning(
                f"BERT ranker not found at {model_path}. Falling back to TF-IDF ranker."
            )
            embedding_type = "tfidf"
            model_path = Path("models") / f"ranking_model_{embedding_type}.pth"
        else:
            st.warning(f"Model not found at {model_path}. Please train the model first.")
            return None, None, None, df
    
    # Pre-compute product embeddings first so we can infer embedding dimension
    if embedding_type == "bert":
        product_texts = df['product_text'].tolist()
    else:
        product_texts = df['product_processed'].tolist()

    product_embeddings = embedder.transform(product_texts)

    # Determine embedding dimension from computed embeddings
    try:
        embedding_dim = int(product_embeddings.shape[1])
    except Exception:
        # Fallbacks
        embedding_dim = 384 if embedding_type == 'bert' else (300 if embedding_type == 'word2vec' else 5000)

    # Initialize model with correct input dimension
    if embedding_type == "bert":
        model = SiameseBERTRanker(embedding_dim=embedding_dim)
    else:
        model = DenseRanker(input_dim=embedding_dim)

    # Load state dict robustly: only copy parameters with matching shapes
    checkpoint = torch.load(model_path, map_location='cpu')
    model_state = model.state_dict()

    matched_keys = []
    skipped_keys = []

    for k, v in checkpoint.items():
        if k in model_state and v.size() == model_state[k].size():
            model_state[k] = v
            matched_keys.append(k)
        else:
            skipped_keys.append(k)

    # Load the updated state dict into the model
    model.load_state_dict(model_state)

    if skipped_keys:
        st.warning(
            f"Model loaded but some checkpoint keys were skipped due to size mismatch: {len(skipped_keys)} keys skipped. "
            "The model may be partially initialized from the checkpoint."
        )

    model.eval()
    
    return model, embedder, product_embeddings, df


def rank_products(query: str, model, embedder, product_embeddings, df, top_k: int = 10):
    """Rank products for a given query."""
    # Encode query
    if isinstance(embedder, BERTEmbedder):
        query_emb = embedder.transform([query])
    else:
        preprocessor = TextPreprocessor()
        query_processed = preprocessor.preprocess(query)
        query_emb = embedder.transform([query_processed])
    
    # Compute scores
    query_tensor = torch.FloatTensor(query_emb).repeat(len(product_embeddings), 1)
    product_tensor = torch.FloatTensor(product_embeddings)
    
    with torch.no_grad():
        scores = model(query_tensor, product_tensor).numpy()
    
    # Get top K
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            'Rank': len(results) + 1,
            'Product Title': df.iloc[idx]['product_title'],
            'Product Description': df.iloc[idx]['product_description'],
            'Relevance Score': f"{scores[idx]:.4f}",
            'Original Label': df.iloc[idx].get('relevance_label', 'N/A')
        })
    
    return results


def main():
    st.set_page_config(
        page_title="Semantic Product Search",
        page_icon="🛍️",
        layout="wide"
    )
    
    st.title("🛍️ Semantic Product Search and Ranking")
    st.markdown("Enter a natural language query to find the most relevant products.")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")

        # Model status indicators
        st.subheader("Model Status")
        model_status = {}
        for m in ["bert", "tfidf", "word2vec"]:
            model_path = Path("models") / f"ranking_model_{m}.pth"
            model_status[m] = model_path.exists()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"BERT\n{'✅' if model_status['bert'] else '❌'}")
        with col2:
            st.markdown(f"TF-IDF\n{'✅' if model_status['tfidf'] else '❌'}")
        with col3:
            st.markdown(f"Word2Vec\n{'✅' if model_status['word2vec'] else '❌'}")

        # Train BERT button if not present
        if not model_status['bert']:
            if st.button("Train BERT Model", key="train_bert_btn"):
                with st.spinner("Training BERT model. This may take several minutes..."):
                    proc = subprocess.Popen(["python", "train.py", "--embedding", "bert"], cwd=str(Path(__file__).parent.parent))
                    while proc.poll() is None:
                        st.info("Training in progress...")
                        time.sleep(5)
                    st.success("BERT model training complete! Please reload the model.")
                    st.session_state.model_loaded = False

        embedding_type = st.selectbox(
            "Embedding Method",
            options=["bert", "tfidf", "word2vec"],
            index=0,
            help="Choose the embedding method used for the model"
        )
        top_k = st.slider(
            "Number of Results",
            min_value=5,
            max_value=20,
            value=10,
            step=5
        )

        if st.button("Load Model"):
            st.session_state.model_loaded = True
    
    # Load model
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    
    if st.session_state.model_loaded:
        with st.spinner("Loading model and product catalog..."):
            model, embedder, product_embeddings, df = load_model_and_data(embedding_type)
        
        if model is None:
            st.error("Failed to load model. Please train the model first using:")
            st.code("python train.py --embedding bert")
            return
    else:
        st.info("👈 Click 'Load Model' in the sidebar to start")
        return
    
    # Query input
    st.header("Search Products")
    query = st.text_input(
        "Enter your query:",
        placeholder="e.g., wireless bluetooth headphones with noise cancellation",
        key="query_input"
    )
    
    if st.button("Search", type="primary") or query:
        if not query:
            st.warning("Please enter a query")
        else:
            with st.spinner("Searching products..."):
                results = rank_products(
                    query,
                    model,
                    embedder,
                    product_embeddings,
                    df,
                    top_k=top_k
                )
            
            if results:
                st.success(f"Found {len(results)} relevant products")
                
                # Display results
                for result in results:
                    with st.expander(
                        f"Rank {result['Rank']}: {result['Product Title'][:80]}... "
                        f"(Score: {result['Relevance Score']})"
                    ):
                        st.write("**Product Title:**", result['Product Title'])
                        st.write("**Description:**", result['Product Description'])
                        st.write("**Relevance Score:**", result['Relevance Score'])
                        if result['Original Label'] != 'N/A':
                            st.write("**Original Label:**", result['Original Label'])
                
                # Summary statistics
                st.subheader("Search Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Results Returned", len(results))
                with col2:
                    avg_score = np.mean([float(r['Relevance Score']) for r in results])
                    st.metric("Average Score", f"{avg_score:.4f}")
                with col3:
                    st.metric("Embedding Method", embedding_type.upper())
            else:
                st.warning("No results found")
    
    # Information section
    with st.expander("ℹ️ About this System"):
        st.markdown("""
        ### Semantic Product Search
        
        This system uses deep learning to understand the semantic meaning of your query
        and rank products based on relevance, not just keyword matching.
        
        **Features:**
        - Natural language query understanding
        - Semantic similarity matching
        - Relevance-based ranking
        - Multiple embedding methods (BERT, TF-IDF, Word2Vec)
        
        **How it works:**
        1. Your query is encoded into a dense vector representation
        2. Product titles and descriptions are also encoded
        3. A neural network computes relevance scores
        4. Products are ranked by relevance score
        
        **Model Architecture:**
        - Siamese network for BERT embeddings
        - Dense neural network for TF-IDF/Word2Vec embeddings
        - Trained on query-product pairs with relevance labels
        """)


if __name__ == "__main__":
    main()

