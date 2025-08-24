# src/evaluate_retrieval.py

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from langchain_community.vectorstores import Chroma

from src.config import (
    CHUNK_PROFILES,
    TOP_K,
    RESULTS_DIR,
    EXPERIMENTS_DIR,
    PROCESSED_DATA_DIR,
    EMBED_MODEL_NAME,
)
from src.embeddings import get_openai_embeddings
    # benötigt fürs Query-Embedding
from src.utils import make_run_name


DEFAULT_EVAL_JSONL = PROCESSED_DATA_DIR / "eval_set.jsonl"
METRICS_CSV = RESULTS_DIR / "metrics.csv"


def load_eval_set(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Eval-Set nicht gefunden: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    # Mini-Schema-Check
    expected = {"qid", "movie_id", "question", "gold_answer", "type"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Eval-Set hat fehlende Felder: {missing}")
    return df


def resolve_runs_arg(runs_arg: str | None) -> List[Tuple[int, int]]:
    """
    --runs all                -> alle Profile aus CHUNK_PROFILES
    --runs run_openai_c500_o50 run_openai_c1000_o100  -> nur diese (Parsing auf (cs, ov))
    --runs run_openai_c500_o50,run_openai_c1800_o180  -> kommasepariert auch ok
    """
    if runs_arg is None or runs_arg.strip().lower() == "all":
        return [(int(cs), int(ov)) for cs, ov in CHUNK_PROFILES]

    # mehrere Namen per Leerzeichen oder Komma
    parts = []
    for token in runs_arg.replace(",", " ").split():
        token = token.strip()
        if token:
            parts.append(token)

    chosen: List[Tuple[int, int]] = []
    for name in parts:
        # erwartet: run_openai_c{cs}_o{ov}
        try:
            segs = name.split("_")
            cseg = next(s for s in segs if s.startswith("c") and s[1:].isdigit())
            oseg = next(s for s in segs if s.startswith("o") and s[1:].isdigit())
            cs = int(cseg[1:])
            ov = int(oseg[1:])
            chosen.append((cs, ov))
        except Exception:
            raise ValueError(f"Konnte Run-Namen nicht parsen: {name}")
    return chosen


def open_vectorstore_for(cs: int, ov: int):
    run_name = make_run_name("openai", cs, ov)  # -> run_openai_c{cs}_o{ov}
    vs_dir = EXPERIMENTS_DIR / run_name / "vector_db"
    if not vs_dir.exists():
        raise FileNotFoundError(f"Vectorstore fehlt: {vs_dir}")
    embeddings = get_openai_embeddings(EMBED_MODEL_NAME)
    vs = Chroma(
        collection_name=run_name,
        embedding_function=embeddings,
        persist_directory=str(vs_dir),
    )
    return run_name, vs


def evaluate_run(
    run_name: str,
    vs: Chroma,
    eval_df: pd.DataFrame,
    top_k: int = TOP_K,
    write_log_dir: Path | None = None,
) -> Dict[str, float | int | str]:
    """
    Führt die Recall@K-Evaluierung für einen Vectorstore durch.
    Optional: schreibt eval_log.jsonl & errors_top5.txt in write_log_dir.
    """
    n_queries = 0
    hits = 0
    errors_captured = 0
    err_lines: List[str] = []

    # Verwende similarity_search_with_score, damit wir Scores im Fehlerlog haben
    for _, row in eval_df.iterrows():
        qid = row["qid"]
        gold_movie_id = str(row["movie_id"]).strip()
        question = str(row["question"]).strip()

        n_queries += 1
        results: List[Tuple] = vs.similarity_search_with_score(question, k=top_k)

        # Hit-Check (movie_id im Metadatenvergleich)
        retrieved_movie_ids = [str(doc.metadata.get("movie_id", "")).strip() for doc, _ in results]
        is_hit = any(mid == gold_movie_id for mid in retrieved_movie_ids)
        if is_hit:
            hits += 1

        # optional Logging pro Query
        if write_log_dir is not None:
            log_path = write_log_dir / "eval_log.jsonl"
            with log_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "qid": qid,
                            "question": question,
                            "gold_movie_id": gold_movie_id,
                            "retrieved": [
                                {
                                    "movie_id": str(doc.metadata.get("movie_id", "")),
                                    "title": str(doc.metadata.get("title", "")),
                                    "score": float(score),
                                }
                                for doc, score in results
                            ],
                            "hit": bool(is_hit),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        # Fehler sammeln (max 5), nur wenn miss
        if not is_hit and errors_captured < 5 and write_log_dir is not None:
            lines = [
                f"QID {qid} | MISS",
                f"  Q: {question}",
                f"  expected movie_id: {gold_movie_id}",
                "  Top-3 retrieved:",
            ]
            for (doc, score) in results:
                lines.append(
                    f"    - title='{doc.metadata.get('title','')}' | movie_id={doc.metadata.get('movie_id','')} | score={score:.6f}"
                )
            lines.append("")
            err_lines.extend(lines)
            errors_captured += 1

    # Fehlerdatei schreiben (falls gewünscht)
    if write_log_dir is not None and err_lines:
        (write_log_dir / "errors_top5.txt").write_text("\n".join(err_lines), encoding="utf-8")

    recall_at_k = hits / n_queries if n_queries else 0.0
    return {
        "run": run_name,
        "n_queries": int(n_queries),
        "hits": int(hits),
        "recall_at_3": round(recall_at_k, 6),
    }


def append_metrics_row(
    row: Dict[str, str | int | float], chunk_size: int, overlap: int, seed_label: str | None = None
) -> None:
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_row = pd.DataFrame(
        [
            {
                "run": row["run"],
                "chunk_size": int(chunk_size),
                "overlap": int(overlap),
                "n_queries": int(row["n_queries"]),
                "hits": int(row["hits"]),
                "recall_at_3": float(row["recall_at_3"]),
                "seed": (seed_label if seed_label is not None else ""),
            }
        ]
    )
    if METRICS_CSV.exists():
        df_row.to_csv(METRICS_CSV, mode="a", header=False, index=False)
    else:
        df_row.to_csv(METRICS_CSV, index=False)
    seed_str = f" | seed={seed_label}" if seed_label else ""
    print(
        f"[METRICS] {row['run']} | cs={chunk_size} ov={overlap} | "
        f"n={row['n_queries']} hits={row['hits']} recall@3={row['recall_at_3']:.4f}{seed_str}"
    )


def main():
    ap = argparse.ArgumentParser(description="Evaluate retrieval Recall@3 for Chroma runs.")
    ap.add_argument(
        "--runs",
        type=str,
        default="all",
        help=(
            "Run-Namen (Leerzeichen oder Komma getrennt), z.B.: "
            "'run_openai_c500_o50 run_openai_c1000_o100' "
            "oder 'all' für alle Profile aus CHUNK_PROFILES"
        ),
    )
    ap.add_argument(
        "--eval-path",
        type=str,
        default=str(DEFAULT_EVAL_JSONL),
        help="Pfad zur eval_set.jsonl (default: data/processed/eval_set.jsonl).",
    )
    ap.add_argument(
        "--seed-label",
        type=str,
        default="",
        help="Optionales Seed-Label (wird in metrics.csv mitgeschrieben).",
    )
    ap.add_argument(
        "--log-details",
        action="store_true",
        help="Schreibt eval_log.jsonl und errors_top5.txt pro Run.",
    )
    args = ap.parse_args()

    eval_df = load_eval_set(Path(args.eval_path))
    chosen_profiles = resolve_runs_arg(args.runs)

    for cs, ov in chosen_profiles:
        run_name = make_run_name("openai", cs, ov)
        log_dir = None
        if args.log_details:
            log_dir = EXPERIMENTS_DIR / run_name
            log_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[INFO] Evaluating run: {run_name} (k={TOP_K}) | eval={args.eval_path}")
        run_name_resolved, vs = open_vectorstore_for(cs, ov)
        assert run_name_resolved == run_name

        res = evaluate_run(
            run_name=run_name,
            vs=vs,
            eval_df=eval_df,
            top_k=TOP_K,
            write_log_dir=log_dir,
        )
        append_metrics_row(res, chunk_size=cs, overlap=ov, seed_label=args.seed_label or None)

    print("\n[INFO] Evaluation abgeschlossen. Metriken in:", METRICS_CSV)


if __name__ == "__main__":
    main()


