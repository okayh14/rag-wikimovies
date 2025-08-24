# src/c_run_multi_seed.py

from __future__ import annotations
import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from src.generate_eval_set import build_eval_set, save_jsonl
from src.evaluate_retrieval import (
    resolve_runs_arg,
    open_vectorstore_for,
    evaluate_run,
    append_metrics_row,
)
from src.config import PROCESSED_DATA_DIR, RESULTS_DIR, EXPERIMENTS_DIR, TOP_K
from src.utils import make_run_name


def aggregate_metrics(metrics_csv: Path, out_csv: Path) -> None:
    """Aggregiert recall_at_3 über Seeds: mean/std je Run + Anzahl Seeds (n_seeds)."""
    if not metrics_csv.exists():
        print(f"[WARN] metrics.csv nicht gefunden: {metrics_csv}")
        return

    df = pd.read_csv(metrics_csv)
    if "seed" not in df.columns:
        df["seed"] = ""  # Fallback, falls alte Zeilen ohne Seed vorhanden sind

    agg = (
        df.groupby(["run", "chunk_size", "overlap"], as_index=False)
          .agg(
              recall_at_3_mean=("recall_at_3", "mean"),
              recall_at_3_std=("recall_at_3", "std"),
              n_seeds=("seed", "nunique"),
              n_queries_sum=("n_queries", "sum"),
              hits_sum=("hits", "sum"),
          )
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_csv, index=False)
    print(f"[INFO] Aggregation gespeichert: {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Run multi-seed generation + evaluation + aggregation.")
    ap.add_argument("--seeds", type=str, default="42,123,2024", help="Kommagetrennte Liste von Seeds.")
    ap.add_argument("--n", type=int, default=500, help="Anzahl Fragen pro Seed.")
    ap.add_argument(
        "--runs",
        type=str,
        default="all",
        help="Welche Runs evaluieren (default: all). Z.B. 'run_openai_c500_o50 run_openai_c1800_o180'.",
    )
    ap.add_argument("--log-details", action="store_true", help="Detail-Logs pro Run schreiben.")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.replace(",", " ").split() if s.strip()]

    METRICS_CSV = RESULTS_DIR / "metrics.csv"
    METRICS_AGG = RESULTS_DIR / "metrics_agg.csv"

    # --- Neu: alte Metriken entfernen, damit kein Spaltenmix entsteht ---
    if METRICS_CSV.exists():
        print(f"[INFO] Entferne alte Metriken: {METRICS_CSV}")
        METRICS_CSV.unlink()
    if METRICS_AGG.exists():
        print(f"[INFO] Entferne alte Aggregation: {METRICS_AGG}")
        METRICS_AGG.unlink()

    print(f"[INFO] Seeds: {seeds}")
    print(f"[INFO] Evaluationsgröße N={args.n}")

    # Evaluiere je Seed
    for seed in seeds:
        print(f"\n========== SEED {seed} ==========")
        # 1) Eval-Set bauen & speichern (seed-spezifischer Dateiname)
        eval_path = PROCESSED_DATA_DIR / f"eval_set_seed{seed}.jsonl"
        df_eval = build_eval_set(n=args.n, seed=seed)
        save_jsonl(df_eval, eval_path)
        print(f"[INFO] Eval-Set gespeichert: {eval_path} | {len(df_eval)} Fragen")

        # 2) Evaluation für ausgewählte Runs
        chosen_profiles: List[Tuple[int, int]] = resolve_runs_arg(args.runs)
        for cs, ov in chosen_profiles:
            run_name = make_run_name("openai", cs, ov)
            log_dir = None
            if args.log_details:
                log_dir = EXPERIMENTS_DIR / run_name
                log_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n[INFO] Evaluating run: {run_name} (seed={seed})")
            _, vs = open_vectorstore_for(cs, ov)

            res = evaluate_run(
                run_name=run_name,
                vs=vs,
                eval_df=df_eval,
                top_k=TOP_K,
                write_log_dir=log_dir,
            )
            append_metrics_row(res, chunk_size=cs, overlap=ov, seed_label=str(seed))

    # 3) Aggregation schreiben (mean/std pro Run)
    aggregate_metrics(METRICS_CSV, METRICS_AGG)
    print("\n[INFO] Multi-Seed Evaluation abgeschlossen.")
    print("[INFO] Einzelmetriken:", METRICS_CSV)
    print("[INFO] Aggregiert    :", METRICS_AGG)


if __name__ == "__main__":
    main()

