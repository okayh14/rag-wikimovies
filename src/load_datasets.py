# src/load_datasets.py
from datasets import load_dataset
from pathlib import Path
import pandas as pd
from src.config import RAW_DATA_DIR

def load_and_save_datasets():
    # Sicherstellen, dass data/raw existiert
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


    # Knowledge-Base-Dataset (Texte/Metadaten)
    print("[INFO] Lade yashassnadig/wikimovies (Texte/Metadaten)...")
    kb_dataset = load_dataset("yashassnadig/wikimovies", split="train") # gibt nur train-split
    kb_df = kb_dataset.to_pandas()
    print(f"[INFO] KB-Dataset geladen: {len(kb_df)} Filme")
    print(f"[INFO] Spalten: {list(kb_df.columns)}")
    kb_outfile = RAW_DATA_DIR / "wikimovies_kb.parquet"
    kb_df.to_parquet(kb_outfile, index=False)
    print(f"[INFO] KB-Dataset gespeichert unter {kb_outfile}")

if __name__ == "__main__":
    load_and_save_datasets()

