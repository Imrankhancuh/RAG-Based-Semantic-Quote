# ==================================================
# ENV FIX (MUST BE AT VERY TOP)
# ==================================================
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ==================================================
# IMPORTS
# ==================================================
import ast
import numpy as np
import pandas as pd
import streamlit as st 
import faiss
from sentence_transformers import SentenceTransformer

# ==================================================
# CONFIG
# ==================================================
CSV_PATH = "english_quotes.csv"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

# ==================================================
# LOAD DATA
# ==================================================
@st.cache_resource
def load_data():
    df = pd.read_csv(CSV_PATH)

    df["quote"] = df["quote"].astype(str)
    df["author"] = df["author"].fillna("unknown")
    df["tags"] = df["tags"].fillna("[]")

    df["text"] = df.apply(
        lambda x: f"{x['quote']} Author: {x['author']} Tags: {x['tags']}",
        axis=1
    )
    return df

# ==================================================
# LOAD MODEL
# ==================================================
@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

# ==================================================
# FAISS INDEX
# ==================================================
@st.cache_resource
def build_index(texts, model):
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, embeddings

# ==================================================
# QUERY PARSER
# ==================================================
def extract_constraints(query):
    q = query.lower()
    author, tag = None, None

    if "einstein" in q:
        author = "einstein"
    if "oscar wilde" in q:
        author = "oscar wilde"
    if "humor" in q:
        tag = "humor"

    return author, tag

# ==================================================
# RAG SEARCH
# ==================================================
def rag_search(query, df, model, index):
    q_emb = model.encode([query], normalize_embeddings=True)
    scores, ids = index.search(q_emb, TOP_K * 3)

    results = df.iloc[ids[0]].copy()
    results["score"] = scores[0]

    author, tag = extract_constraints(query)

    if author:
        results = results[results["author"].str.lower().str.contains(author)]

    if tag:
        results = results[results["tags"].str.lower().str.contains(tag)]

    results = results.head(TOP_K)

    tags = []
    for t in results["tags"]:
        try:
            tags.extend(ast.literal_eval(t))
        except:
            pass

    structured = {
        "query": query,
        "quotes": results["quote"].tolist(),
        "authors": list(set(results["author"].tolist())),
        "tags": list(set(tags)),
        "summary": f"{len(results)} quotes retrieved"
    }

    return structured, results["score"].values

# ==================================================
# STREAMLIT UI
# ==================================================
def main():
    st.set_page_config("RAG Quote Search", layout="wide")
    st.title("📚 RAG-Based Quote Retrieval")

    with st.spinner("Loading data..."):
        df = load_data()

    with st.spinner("Loading model..."):
        model = load_model()

    with st.spinner("Building FAISS index..."):
        index, _ = build_index(df["text"].tolist(), model)

    query = st.text_input("Ask a question")

    if st.button("🔍 Search") and query:
        result, scores = rag_search(query, df, model, index)

        st.subheader("Structured Output")
        st.json(result)

        st.subheader("RAG Evaluation")
        st.json({
            "avg_similarity": float(np.mean(scores)) if len(scores) else 0,
            "max_similarity": float(np.max(scores)) if len(scores) else 0,
            "documents": len(scores)
        })

# ==================================================
# ENTRY POINT
# ==================================================
if __name__ == "__main__":
    main()
