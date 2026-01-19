# preprocess.py
import os
import pandas as pd
from datasets import load_dataset
import unicodedata

def clean_text(text):
    if not isinstance(text, str):
        return text
    # Normalize unicode characters
    text = unicodedata.normalize("NFKC", text)
    return text.strip().lower()

def preprocess_data():
    # Create data directory if not exists
    os.makedirs("data", exist_ok=True)

    # Load dataset
    dataset = load_dataset("Abirate/english_quotes")
    df = pd.DataFrame(dataset["train"])

    # Clean columns
    df["quote"] = df["quote"].apply(clean_text)
    df["author"] = df["author"].fillna("unknown").apply(clean_text)
    df["tags"] = df["tags"].apply(lambda x: x if isinstance(x, list) else [])

    # Save CSV with UTF-8 BOM (Excel-safe)
    df.to_csv(
        "data/quotes.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("✅ Dataset saved correctly with UTF-8 encoding (no â€œ issue)")

if __name__ == "__main__":
    preprocess_data()
