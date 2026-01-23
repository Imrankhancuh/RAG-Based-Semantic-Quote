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
from sklearn.preprocessing import normalize

# ==================================================
# CONFIG
# ==================================================
CSV_PATH = "english_quotes.csv"
MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"
TOP_K = 5

# ==================================================
# STREAMLIT CONFIG
# ==================================================
st.set_page_config(
    page_title="RAG Quote Retrieval",
    layout="wide"
)

# ==================================================
# DATA LOADING
# ==================================================
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    df["quote"] = df["quote"].astype(str)
    df["author"] = df["author"].fillna("Unknown")
    df["tags"] = df["tags"].fillna("[]")

    df["text"] = (
        df["quote"] +
        " Author: " + df["author"] +
        " Tags: " + df["tags"]
    )
    return df

# ==================================================
# MODEL LOADING (RUNTIME ONLY)
# ==================================================
@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

# ==================================================
# FAISS INDEX
# ==================================================
@st.cache_resource(show_spinner=False)
def build_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

# ==================================================
# RAG QUERY
# ==================================================
def rag_query(query, df, model, index):
    q_emb = model.encode([query])
    q_emb = normalize(q_emb)

    scores, idx = index.search(q_emb, TOP_K)
    results = df.iloc[idx[0]].copy()
    results["score"] = scores[0]

    tags = []
    for t in results["tags"]:
        try:
            tags.extend(ast.literal_eval(t))
        except:
            pass

    return {
        "query": query,
        "quotes": results["quote"].tolist(),
        "authors": list(set(results["author"].tolist())),
        "tags": list(set(tags)),
        "summary": f"{len(results)} quotes retrieved"
    }, results

# ==================================================
# MAIN APP
# ==================================================
def main():
    st.title("📚 RAG-Based Quote Retrieval")

    with st.spinner("Loading dataset..."):
        df = load_data()

    with st.spinner("Loading embedding model..."):
        model = load_model()

    with st.spinner("Building vector index..."):
        embeddings = model.encode(df["text"].tolist(), show_progress_bar=False)
        embeddings = normalize(embeddings)
        index = build_index(embeddings)

    query = st.text_input("Ask something (e.g. wisdom, life, humor)")

    if st.button("🔍 Search") and query.strip():
        response, sources = rag_query(query, df, model, index)

        st.subheader("Structured Response")
        st.json(response)

        st.subheader("Retrieved Quotes")
        st.dataframe(
            sources[["quote", "author", "score"]],
            use_container_width=True
        )

if __name__ == "__main__":
    main()
