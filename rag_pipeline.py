"""
rag_pipeline.py — Lightweight RAG Pipeline for CineInsight AI
Embeds dataset rows, stores in FAISS, retrieves relevant subset per query.
"""
import os
import pickle
import numpy as np
import pandas as pd

# Lazy imports to avoid slow startup if not needed
_model = None
_index = None
_metadata = None


def _get_embedding_model():
    """Lazily loads the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


def _row_to_text(row):
    """Converts a DataFrame row to a searchable text string."""
    parts = []
    parts.append(f"Title: {row.get('title', 'Unknown')}")
    parts.append(f"Type: {row.get('type', 'Unknown')}")
    parts.append(f"Genre: {row.get('listed_in', 'Unknown')}")
    parts.append(f"Country: {row.get('country', 'Unknown')}")
    parts.append(f"Rating: {row.get('rating', 'Unknown')}")
    parts.append(f"Year: {row.get('release_year', 'Unknown')}")
    parts.append(f"Duration: {row.get('duration', 'Unknown')}")
    
    desc = row.get('description', '')
    if pd.notna(desc) and len(str(desc)) > 10:
        parts.append(f"Description: {desc}")
    
    return " | ".join(parts)


def build_index(df, cache_path="faiss_index.pkl"):
    """
    Builds a FAISS index from the DataFrame.
    Caches the index to disk for faster subsequent loads.
    
    Args:
        df: pandas DataFrame with Netflix data
        cache_path: path to save/load the cached index
    Returns:
        dict with 'index', 'metadata', 'embeddings'
    """
    global _index, _metadata
    import faiss
    
    # Check cache
    if os.path.exists(cache_path):
        print("Loading cached FAISS index...")
        with open(cache_path, 'rb') as f:
            cached = pickle.load(f)
            _index = cached['index']
            _metadata = cached['metadata']
            return cached
    
    print("Building FAISS index (first time — may take 30-60 seconds)...")
    model = _get_embedding_model()
    
    # Convert each row to text
    texts = df.apply(_row_to_text, axis=1).tolist()
    
    # Generate embeddings
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    embeddings = np.array(embeddings).astype('float32')
    
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    
    # Build FAISS index (Inner Product = cosine similarity after normalization)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    # Store metadata (row indices and text representations)
    metadata = {
        'texts': texts,
        'indices': list(range(len(df))),
        'df_columns': df.columns.tolist()
    }
    
    # Cache to disk
    cached = {'index': index, 'metadata': metadata, 'embeddings': embeddings}
    with open(cache_path, 'wb') as f:
        pickle.dump(cached, f)
    
    _index = index
    _metadata = metadata
    
    print(f"FAISS index built with {len(texts)} documents, dimension={dimension}")
    return cached


def retrieve(query, df, k=20, cache_path="faiss_index.pkl"):
    """
    Retrieves the top-k most relevant rows from the DataFrame for a given query.
    
    Args:
        query: user's natural language query
        df: the full DataFrame
        k: number of results to retrieve
        cache_path: path to the FAISS index cache
    Returns:
        DataFrame subset of the most relevant rows
    """
    global _index, _metadata
    import faiss
    
    # Build index if not already built
    if _index is None:
        build_index(df, cache_path)
    
    model = _get_embedding_model()
    
    # Encode query
    query_embedding = model.encode([query]).astype('float32')
    faiss.normalize_L2(query_embedding)
    
    # Search
    k = min(k, _index.ntotal)
    scores, indices = _index.search(query_embedding, k)
    
    # Get the matching rows
    valid_indices = [int(i) for i in indices[0] if 0 <= i < len(df)]
    result_df = df.iloc[valid_indices].copy()
    result_df['relevance_score'] = scores[0][:len(valid_indices)]
    
    return result_df


def get_context_string(query, df, k=20):
    """
    Returns a formatted text context of the most relevant rows for LLM consumption.
    
    Args:
        query: user query
        df: full DataFrame
        k: number of rows to retrieve
    Returns:
        Formatted string with relevant data context
    """
    result_df = retrieve(query, df, k=k)
    
    if result_df.empty:
        return "No relevant data found for this query."
    
    lines = [f"=== Retrieved {len(result_df)} most relevant entries for: '{query}' ===\n"]
    
    # Summary statistics of retrieved subset
    lines.append(f"Types: {result_df['type'].value_counts().to_dict()}")
    
    if 'rating' in result_df.columns:
        lines.append(f"Ratings: {result_df['rating'].value_counts().to_dict()}")
    
    if 'country' in result_df.columns:
        countries = result_df['country'].dropna().value_counts().head(5).to_dict()
        lines.append(f"Top Countries: {countries}")
    
    lines.append(f"Year Range: {result_df['release_year'].min()} - {result_df['release_year'].max()}")
    lines.append("")
    
    # Individual rows (compact format)
    for idx, row in result_df.head(15).iterrows():
        lines.append(
            f"- {row.get('title', 'N/A')} | {row.get('type', 'N/A')} | "
            f"{row.get('listed_in', 'N/A')} | {row.get('country', 'N/A')} | "
            f"{row.get('rating', 'N/A')} | {row.get('release_year', 'N/A')} | "
            f"{row.get('duration', 'N/A')}"
        )
    
    if len(result_df) > 15:
        lines.append(f"... and {len(result_df) - 15} more entries")
    
    return "\n".join(lines)


def clear_cache(cache_path="faiss_index.pkl"):
    """Removes the cached FAISS index."""
    global _index, _metadata
    _index = None
    _metadata = None
    if os.path.exists(cache_path):
        os.remove(cache_path)
        print("FAISS cache cleared.")


if __name__ == "__main__":
    from data_loader import load_data
    
    df = load_data()
    
    print("Building index...")
    build_index(df)
    
    test_queries = [
        "action movies from Japan",
        "horror TV shows",
        "family-friendly content from India",
        "recent crime documentaries"
    ]
    
    for q in test_queries:
        print(f"\n{'='*50}")
        print(f"Query: {q}")
        print(f"{'='*50}")
        results = retrieve(q, df, k=5)
        for _, row in results.iterrows():
            print(f"  [{row.get('relevance_score', 0):.3f}] {row['title']} | {row['listed_in']} | {row['country']}")
