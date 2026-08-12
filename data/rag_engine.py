import os
import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Store paths
INDEX_PATH = "data/netflix_descriptions.index"
MODEL_NAME = 'all-MiniLM-L6-v2'

def build_or_load_index(df: pd.DataFrame, force_rebuild=False):
    """Builds a FAISS index from the description column or loads an existing one."""
    model = SentenceTransformer(MODEL_NAME)
    
    if os.path.exists(INDEX_PATH) and not force_rebuild:
        print("Loading existing FAISS index...")
        index = faiss.read_index(INDEX_PATH)
        return index, model
        
    print("Building FAISS index for RAG (this may take a minute)...")
    descriptions = df['description'].fillna("").tolist()
    
    # Generate embeddings
    embeddings = model.encode(descriptions, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')
    
    # Initialize FAISS Index (L2 distance)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    
    # Add vectors
    index.add(embeddings)
    
    # Save index
    faiss.write_index(index, INDEX_PATH)
    print(f"Index saved to {INDEX_PATH}")
    
    return index, model

def retrieve_relevant_rows(query: str, df: pd.DataFrame, index, model, k=5):
    """Retrieves the top-k most relevant rows based on semantic similarity to the query."""
    query_vector = model.encode([query]).astype('float32')
    
    # Search the index
    distances, indices = index.search(query_vector, k)
    
    # Fetch the corresponding rows
    relevant_indices = indices[0]
    
    # Return as a list of dictionaries for the LLM context
    results = []
    for idx in relevant_indices:
        if idx < len(df):  # Safety check
            row = df.iloc[idx]
            results.append({
                "title": row["title"],
                "type": row["type"],
                "genres": row["listed_in"],
                "description": row["description"]
            })
    return results
