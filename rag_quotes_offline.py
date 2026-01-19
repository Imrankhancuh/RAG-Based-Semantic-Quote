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
import torch

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

# ==================================================
# CONFIG
# ==================================================
CSV_PATH = "english_quotes.csv"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FINETUNED_PATH = "./finetuned_quote_model"
TOP_K = 5

# ==================================================
# DATA PREPARATION
# ==================================================
@st.cache_resource
def load_and_clean_data():
    df = pd.read_csv(CSV_PATH)

    df["quote"] = df["quote"].astype(str).str.strip()
    df["author"] = df["author"].fillna("unknown")
    df["tags"] = df["tags"].fillna("[]")

    df["text"] = df.apply(
        lambda x: f"{x['quote']} Author: {x['author']} Tags: {x['tags']}",
        axis=1
    )
    return df

# ==================================================
# MODEL FINE-TUNING
# ==================================================
def fine_tune_model(df):
    if os.path.exists(FINETUNED_PATH):
        return SentenceTransformer(FINETUNED_PATH)

    model = SentenceTransformer(BASE_MODEL)

    train_df, _ = train_test_split(df, test_size=0.9, random_state=42)

    train_examples = [
        InputExample(texts=[row["text"], row["quote"]])
        for _, row in train_df.iterrows()
    ]

    dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
    loss = losses.MultipleNegativesRankingLoss(model)

    model.fit(
        train_objectives=[(dataloader, loss)],
        epochs=1,
        warmup_steps=50,
        show_progress_bar=True
    )

    model.save(FINETUNED_PATH)
    return model

# ==================================================
# FAISS INDEX
# ==================================================
@st.cache_resource
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

# ==================================================
# QUERY PARSING
# ==================================================
def extract_query_constraints(query: str):
    q = query.lower()
    author = None
    tag = None

    if "einstein" in q:
        author = "einstein"
    if "oscar wilde" in q:
        author = "oscar wilde"
    if "tagged" in q:
        tag = q.split("tagged")[-1].replace("'", "").strip()
    if "humor" in q:
        tag = "humor"

    return author, tag

# ==================================================
# RAG PIPELINE
# ==================================================
def rag_query(query, df, model, index):
    q_emb = model.encode([query], normalize_embeddings=True)
    scores, idx = index.search(q_emb, TOP_K * 3)

    retrieved = df.iloc[idx[0]].copy()
    retrieved["score"] = scores[0]

    author_filter, tag_filter = extract_query_constraints(query)

    if author_filter:
        retrieved = retrieved[retrieved["author"].str.lower().str.contains(author_filter)]

    if tag_filter:
        retrieved = retrieved[retrieved["tags"].str.lower().str.contains(tag_filter)]

    retrieved = retrieved.head(TOP_K)

    tags = []
    for t in retrieved["tags"]:
        try:
            tags.extend(ast.literal_eval(t))
        except:
            pass

    structured = {
        "query": query,
        "quotes": retrieved["quote"].tolist(),
        "authors": list(set(retrieved["author"].tolist())),
        "tags": list(set(tags)),
        "summary": f"{len(retrieved)} relevant quotes retrieved."
    }

    return structured, retrieved, retrieved["score"].values

# ==================================================
# RAG EVALUATION
# ==================================================
def offline_rag_evaluation(query, scores):
    return {
        "avg_similarity": float(np.mean(scores)) if len(scores) else 0.0,
        "max_similarity": float(np.max(scores)) if len(scores) else 0.0,
        "retrieved_documents": len(scores)
    }

# ==================================================
# STREAMLIT APP
# ==================================================
def main():
    st.set_page_config(page_title="RAG Quote Retrieval", layout="wide")
    st.title("📚 RAG-Based Semantic Quote Retrieval")

    with st.spinner("Loading dataset..."):
        df = load_and_clean_data()

    with st.spinner("Loading / Fine-tuning model..."):
        model = fine_tune_model(df)

    with st.spinner("Building FAISS index..."):
        embeddings = model.encode(
            df["text"].tolist(),
            normalize_embeddings=True,
            show_progress_bar=True
        )
        index = build_faiss_index(embeddings)

    query = st.text_input("Enter your query")

    if st.button("🔍 Search"):
        result, sources, scores = rag_query(query, df, model, index)

        st.subheader("Structured Response")
        st.json(result)

        st.subheader("RAG Evaluation")
        st.json(offline_rag_evaluation(query, scores))

# ==================================================
# ENTRY POINT
# ==================================================
if __name__ == "__main__":
    main()
