# src/build_chunks.py

from pathlib import Path
from typing import Dict, List
import time, pickle
from src.chunking import build_documents_for_file, get_chunk_profiles
from src.config import KNOWLEDGE_BASE_DIR, EXPERIMENTS_DIR


def build_chunks_for_all() -> Dict[str, List]:
    """
    Lädt alle .md-Dateien der Knowledge Base und chunkt sie nach den Profilen
    aus src/config.py. Speichert die Ergebnisse zusätzlich als Pickle-Dateien
    unter experiments/runs/chunks_<profil>.pkl.
    Gibt ein Dict zurück: {profil_name: [Documents]}.
    """
    kb_dir = KNOWLEDGE_BASE_DIR / "movies"
    files = sorted(kb_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"Keine Markdown-Dateien gefunden in {kb_dir}")

    profiles = get_chunk_profiles()
    results: Dict[str, List] = {}

    for cs, ov in profiles:
        run_name = f"c{cs}_o{ov}"
        print(f"\n[INFO] Baue Chunks für Profil {run_name} ...")
        start = time.time()

        docs = []
        for f in files:
            docs.extend(build_documents_for_file(f, cs, ov))

        dur = time.time() - start
        print(f"[INFO] Profil {run_name}: {len(docs)} Chunks gebaut in {dur:.1f}s")

        # --- NEU: speichern als Pickle ---
        out_file = EXPERIMENTS_DIR / f"chunks_{run_name}.pkl"
        with open(out_file, "wb") as f:
            pickle.dump(docs, f)
        print(f"[INFO] Chunks gespeichert: {out_file}")

        results[run_name] = docs

    return results


if __name__ == "__main__":
    all_chunks = build_chunks_for_all()
    for k, v in all_chunks.items():
        print(f"[INFO] {k}: {len(v)} Chunks insgesamt")

