"""Smoke test for the Streamlit app backend: load models and run sample queries."""
from web_app.app import load_model_and_data, rank_products

SAMPLES = [
    "wireless bluetooth headphones with noise cancellation",
    "adjustable laptop stand ergonomic",
    "iphone 14 protective case",
]


def run_tests(embedding_type: str):
    print(f"\n--- Testing {embedding_type.upper()} pipeline ---")
    model, embedder, product_embeddings, df = load_model_and_data(embedding_type)
    if model is None:
        print("Model failed to load. Skipping.")
        return

    for q in SAMPLES:
        results = rank_products(q, model, embedder, product_embeddings, df, top_k=3)
        print(f"\nQuery: {q}")
        for r in results:
            print(f"  Rank {r['Rank']}: {r['Product Title'][:60]} (Score: {r['Relevance Score']})")


if __name__ == '__main__':
    run_tests('tfidf')
    run_tests('word2vec')
