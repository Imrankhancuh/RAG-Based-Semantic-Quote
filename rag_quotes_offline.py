# # ==================================================
# # ENV FIX (MUST BE AT VERY TOP)
# # ==================================================
# import os
# os.environ["TOKENIZERS_PARALLELISM"] = "false"

# # ==================================================
# # IMPORTS
# # ==================================================
# import ast
# import numpy as np
# import pandas as pd
# import streamlit as st
# import faiss

# from sentence_transformers import SentenceTransformer
# from sklearn.preprocessing import normalize

# # ==================================================
# # CONFIG
# # ==================================================
# CSV_PATH = "english_quotes.csv"
# MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"
# TOP_K = 5

# # ==================================================
# # STREAMLIT CONFIG
# # ==================================================
# st.set_page_config(
#     page_title="RAG Quote Retrieval",
#     layout="wide"
# )

# # ==================================================
# # DATA LOADING
# # ==================================================
# @st.cache_data
# def load_data():
#     df = pd.read_csv(CSV_PATH)
#     df["quote"] = df["quote"].astype(str)
#     df["author"] = df["author"].fillna("Unknown")
#     df["tags"] = df["tags"].fillna("[]")

#     df["text"] = (
#         df["quote"] +
#         " Author: " + df["author"] +
#         " Tags: " + df["tags"]
#     )
#     return df

# # ==================================================
# # MODEL LOADING (RUNTIME ONLY)
# # ==================================================
# @st.cache_resource(show_spinner=False)
# def load_model():
#     return SentenceTransformer(
#         MODEL_NAME,
#         device="cpu"
#     )

# # ==================================================
# # FAISS INDEX
# # ==================================================
# @st.cache_resource(show_spinner=False)
# def build_index(embeddings):
#     dim = embeddings.shape[1]
#     index = faiss.IndexFlatIP(dim)
#     index.add(embeddings)
#     return index

# # ==================================================
# # RAG QUERY
# # ==================================================
# def rag_query(query, df, model, index):
#     q_emb = model.encode([query])
#     q_emb = normalize(q_emb)

#     scores, idx = index.search(q_emb, TOP_K)
#     results = df.iloc[idx[0]].copy()
#     results["score"] = scores[0]

#     tags = []
#     for t in results["tags"]:
#         try:
#             tags.extend(ast.literal_eval(t))
#         except:
#             pass

#     return {
#         "query": query,
#         "quotes": results["quote"].tolist(),
#         "authors": list(set(results["author"].tolist())),
#         "tags": list(set(tags)),
#         "summary": f"{len(results)} quotes retrieved"
#     }, results

# # ==================================================
# # MAIN APP
# # ==================================================
# def main():
#     st.title("📚 RAG-Based Quote Retrieval")

#     with st.spinner("Loading dataset..."):
#         df = load_data()

#     with st.spinner("Loading embedding model..."):
#         model = load_model()

#     with st.spinner("Building vector index..."):
#         embeddings = model.encode(df["text"].tolist(), show_progress_bar=False)
#         embeddings = normalize(embeddings)
#         index = build_index(embeddings)

#     query = st.text_input("Ask something (e.g. wisdom, life, humor)")

#     if st.button("🔍 Search") and query.strip():
#         response, sources = rag_query(query, df, model, index)

#         st.subheader("Structured Response")
#         st.json(response)

#         st.subheader("Retrieved Quotes")
#         st.dataframe(
#             sources[["quote", "author", "score"]],
#             use_container_width=True
#         )

# if __name__ == "__main__":
#     main()

import os
import ast
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics.pairwise import cosine_similarity

# ===============================
# CONFIG
# ===============================
CSV_PATH = "english_quotes.csv"
TOP_K = 5

st.set_page_config(page_title="RAG Quote Retrieval", layout="wide")

# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    df["quote"] = df["quote"].astype(str)
    df["author"] = df["author"].fillna("Unknown")
    df["tags"] = df["tags"].fillna("[]")

    df["text"] = df["quote"] + " Author: " + df["author"]
    return df

# ===============================
# SIMPLE EMBEDDINGS (NO ML MODEL)
# ===============================
@st.cache_resource
def build_embeddings(texts):
    # lightweight hashing-based embeddings
    vectors = []
    for t in texts:
        vec = np.zeros(512)
        for w in t.lower().split():
            vec[hash(w) % 512] += 1
        vectors.append(vec)
    return np.array(vectors)

# ===============================
# RAG QUERY
# ===============================
def rag_query(query, df, embeddings):
    q_vec = np.zeros(512)
    for w in query.lower().split():
        q_vec[hash(w) % 512] += 1

    sims = cosine_similarity([q_vec], embeddings)[0]
    top_idx = np.argsort(sims)[::-1][:TOP_K]

    results = df.iloc[top_idx]
    scores = sims[top_idx]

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
        "avg_similarity": float(scores.mean())
    }, results

# ===============================
# MAIN APP
# ===============================
def main():
    st.title("📚 RAG-Based Semantic Quote Retrieval")

    df = load_data()
    embeddings = build_embeddings(df["text"].tolist())

    query = st.text_input("Ask something (quotes, authors, tags,)")

    if st.button("🔍 Search") and query.strip():
        result, sources = rag_query(query, df, embeddings)

        st.subheader("Structured Response")
        st.json(result)

        st.subheader("Retrieved Quotes")
        st.dataframe(
            sources[["quote", "author"]],
            use_container_width=True
        )

if __name__ == "__main__": 
    main()
