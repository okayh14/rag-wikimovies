# src/choose_chunk_profiles.py

from __future__ import annotations
from pathlib import Path
import re, math, json
import statistics as stats
from typing import List, Dict
import tiktoken

from src.config import KNOWLEDGE_BASE_DIR, RESULTS_DIR

_YAML_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

def load_body(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = _YAML_RE.match(text)
    return text[m.end():].strip() if m else text.strip()

def count_tokens_fast(enc, text: str) -> int:
    return len(enc.encode(text or ""))

def expected_chunks(total_tokens: int, chunk_size: int, overlap: int) -> int:
    if total_tokens <= chunk_size:
        return 1
    stride = max(1, chunk_size - overlap)
    return 1 + math.ceil((total_tokens - chunk_size) / stride)

def suggest_profiles(token_lengths: List[int],
                     candidate_sizes: List[int],
                     overlap_ratio: float = 0.10
                     ) -> Dict[str, Dict[str, int]]:
    rows = []
    for S in candidate_sizes:
        O = max(1, int(round(S * overlap_ratio)))
        n_list = [expected_chunks(T, S, O) for T in token_lengths]
        mean_chunks = stats.mean(n_list)
        rows.append({"chunk_size": S, "overlap": O, "mean_chunks": mean_chunks})

    # A: viele (>=3), wähle größtes S, das noch >=3 erreicht
    A_candidates = [r for r in rows if r["mean_chunks"] >= 3.0]
    A = (sorted(A_candidates, key=lambda r: r["chunk_size"])[-1]
         if A_candidates else rows[0])

    # B: ≈2, wähle S mit kleinstem |mean-2|
    B = min(rows, key=lambda r: abs(r["mean_chunks"] - 2.0))

    # C: ≈1–1.4, wähle kleinstes S mit mean <=1.4; sonst größtes S (nahe 1)
    C_candidates = [r for r in rows if r["mean_chunks"] <= 1.4]
    C = (sorted(C_candidates, key=lambda r: r["chunk_size"])[0]
         if C_candidates else rows[-1])

    return {
        "A_many": {"chunk_size": A["chunk_size"], "overlap": A["overlap"]},
        "B_few":  {"chunk_size": B["chunk_size"], "overlap": B["overlap"]},
        "C_one":  {"chunk_size": C["chunk_size"], "overlap": C["overlap"]},
        "grid": rows,
    }

def main(batch_log_every: int = 100, overlap_ratio: float = 0.10):
    kb = KNOWLEDGE_BASE_DIR / "movies"
    files = sorted(kb.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"Keine Markdown-Dateien in {kb}")

    enc = tiktoken.get_encoding("cl100k_base")
    lengths = []

    total = len(files)
    print(f"[INFO] Scanne Knowledge Base: {total} Dateien gefunden.", flush=True)

    for i, p in enumerate(files, 1):
        body = load_body(p)
        lengths.append(count_tokens_fast(enc, body))
        if i % batch_log_every == 0 or i == 1 or i == total:
            print(f"[INFO] {i}/{total} Dateien verarbeitet...", flush=True)

    # Kennzahlen
    N = len(lengths)
    q50 = stats.median(lengths)
    q75 = stats.quantiles(lengths, n=4)[2]   # 75%-Quantil
    q90 = stats.quantiles(lengths, n=10)[8]  # 90%-Quantil
    print(f"[INFO] Filme: {N}  |  median={int(q50)}  p75={int(q75)}  p90={int(q90)}  max={max(lengths)}", flush=True)

    # Kandidatenraster
    candidates = [300, 400, 500, 600, 700, 800, 1000, 1200, 1500, 1800, 2000]
    suggestion = suggest_profiles(lengths, candidates, overlap_ratio=overlap_ratio)

    print("\n[INFO] Vorschlag (A/B/C):", flush=True)
    for k in ["A_many", "B_few", "C_one"]:
        cs = suggestion[k]["chunk_size"]
        ov = suggestion[k]["overlap"]
        print(f"  {k}: chunk_size={cs}, overlap={ov}", flush=True)

    print("\n[INFO] Raster (Auszug):", flush=True)
    for r in suggestion["grid"]:
        if r["chunk_size"] in [300, 500, 800, 1000, 1500, 2000]:
            print(f"  S={r['chunk_size']:<4}  O={r['overlap']:<3}  mean_chunks≈{r['mean_chunks']:.2f}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "chunk_profile_suggestion.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(suggestion, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] gespeichert: {out}", flush=True)

if __name__ == "__main__":
    main()

