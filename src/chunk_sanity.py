# src/chunk_sanity.py

from __future__ import annotations
import statistics as stats
from src.chunking import sample_kb_files, build_documents_for_file, get_chunk_profiles

def run(sample_n: int = 5):
    files = sample_kb_files(sample_n)
    profiles = get_chunk_profiles()

    print(f"[INFO] Teste {len(files)} Dateien:")
    for f in files:
        print("  -", f.name)

    for cs, ov in profiles:
        print(f"\n=== Profil: chunk_size={cs}, overlap={ov} ===")
        for p in files:
            docs = build_documents_for_file(p, cs, ov)
            lengths = [d.metadata["n_tokens"] for d in docs]
            if lengths:
                print(f"{p.name:50s}  #chunks={len(lengths):3d}  "
                      f"avg={round(stats.mean(lengths),2):6}  "
                      f"min={min(lengths):4}  max={max(lengths):5}")
            else:
                print(f"{p.name:50s}  (keine Chunks)")

if __name__ == "__main__":
    run(sample_n=5)
