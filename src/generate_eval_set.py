# src/generate_eval_set.py

from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, set_seeds

IN_PATH = PROCESSED_DATA_DIR / "wikimovies_clean.parquet"
DEFAULT_JSONL = PROCESSED_DATA_DIR / "eval_set.jsonl"
DEFAULT_PARQUET = PROCESSED_DATA_DIR / "eval_set.parquet"  # optional

# ---------- kleine Helfer ----------

def to_pylist(x) -> List[str]:
    """cast robust zu list[str]."""
    if isinstance(x, list):
        return [str(i).strip() for i in x if str(i).strip()]
    if isinstance(x, np.ndarray):
        return [str(i).strip() for i in x.tolist() if str(i).strip()]
    if pd.isna(x) or x is None:
        return []
    # fallback: einzelner String -> Liste mit einem Element
    s = str(x).strip()
    if not s:
        return []
    return [s]

def has_value(x) -> bool:
    if isinstance(x, (list, np.ndarray)):
        return len(to_pylist(x)) > 0
    return pd.notna(x) and str(x).strip() != ""

def make_question(row: pd.Series, qtype: str) -> Dict[str, Any]:
    title = str(row["title"]).strip()
    year = row["year"] if pd.notna(row["year"]) else None

    if qtype == "director":
        # Jahr nur in Klammern, wenn vorhanden
        y = f" ({int(year)})" if year is not None else ""
        q = f"Who directed {title}{y}?"
        gold = str(row["director"]).strip()
        return {"question": q, "gold_answer": gold, "type": "director"}

    if qtype == "year":
        q = f"In which year was {title} released?"
        # Year als String speichern (verhindert gemischte Spaltentypen)
        gold = str(int(row["year"]))
        return {"question": q, "gold_answer": gold, "type": "year"}

    if qtype == "cast":
        cast_list = to_pylist(row["cast"])
        # einen beliebigen Namen als Gold auswählen (Reproduktion via gesetztem Seed)
        gold = random.choice(cast_list)
        q = f"Name one lead actor in {title}."
        return {"question": q, "gold_answer": gold, "type": "cast"}

    raise ValueError(f"Unknown qtype: {qtype}")

# ---------- Hauptlogik ----------

def build_eval_set(n: int, seed: int) -> pd.DataFrame:
    set_seeds(seed)

    if not IN_PATH.exists():
        raise FileNotFoundError(f"Input not found: {IN_PATH}")

    df = pd.read_parquet(IN_PATH, engine="pyarrow")

    # minimale Schema-Sanity
    expected = {"movie_id", "title", "year", "director", "cast"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in clean parquet: {missing}")

    # zulässige Fragetypen je Film sammeln
    candidates: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        allowed = []
        if has_value(row["director"]):
            allowed.append("director")
        if pd.notna(row["year"]):
            allowed.append("year")
        if has_value(row["cast"]):
            allowed.append("cast")

        if not allowed:
            continue  # Film hat keine nutzbaren Felder

        qtype = random.choice(allowed)  # genau 1 Typ pro Film
        q_rec = make_question(row, qtype)
        candidates.append({
            "movie_id": str(row["movie_id"]).strip(),
            "title": str(row["title"]).strip(),
            **q_rec
        })

    if len(candidates) == 0:
        raise RuntimeError("No eligible questions could be generated.")

    # mischen + N ziehen
    random.shuffle(candidates)
    subset = candidates[: min(n, len(candidates))]

    # QIDs vergeben
    records = []
    for i, rec in enumerate(subset, start=1):
        records.append({
            "qid": f"q{i:05d}",
            "movie_id": rec["movie_id"],
            "question": rec["question"],
            "gold_answer": rec["gold_answer"],
            "type": rec["type"],
        })

    return pd.DataFrame.from_records(records)

def save_jsonl(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(json.dumps({
                "qid": row["qid"],
                "movie_id": row["movie_id"],
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "type": row["type"],
            }, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser(description="Generate evaluation set for WikiMovies RAG.")
    ap.add_argument("--n", type=int, default=500, help="Number of questions to sample.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    ap.add_argument("--out", type=str, default="", help="Output JSONL path (default: data/processed/eval_set.jsonl).")
    ap.add_argument("--save-parquet", action="store_true", help="Also save eval_set.parquet.")
    args = ap.parse_args()

    out_jsonl = Path(args.out) if args.out else DEFAULT_JSONL
    out_parquet = (Path(args.out).with_suffix(".parquet")
                   if args.out else DEFAULT_PARQUET)

    df_eval = build_eval_set(n=args.n, seed=args.seed)

    save_jsonl(df_eval, out_jsonl)
    print(f"[INFO] Saved JSONL: {out_jsonl} ({len(df_eval)} questions)")

    if args.save_parquet:
        df_eval = df_eval.copy()
        df_eval["gold_answer"] = df_eval["gold_answer"].astype(str)  # Safety für Parquet
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        df_eval.to_parquet(out_parquet, index=False, engine="pyarrow")
        print(f"[INFO] Saved Parquet: {out_parquet}")

    # Quick-Check
    print("\n[INFO] Sample (10):")
    for _, r in df_eval.sample(n=min(10, len(df_eval)), random_state=args.seed).iterrows():
        print(f"- [{r['type']}] {r['question']}  ->  {r['gold_answer']} (movie_id={r['movie_id']})")

    print("\n[INFO] Type distribution:")
    print(df_eval["type"].value_counts().to_string())

if __name__ == "__main__":
    main()
