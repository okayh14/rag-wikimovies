# src/collect_build_stats.py

from __future__ import annotations
from pathlib import Path
import os, json, pickle
from statistics import mean
from langchain_community.vectorstores import Chroma

from src.config import CHUNK_PROFILES, EXPERIMENTS_DIR, EMBED_MODEL_NAME
from src.utils import make_run_name


def folder_size_mb(path: Path) -> float:
    """Größe eines Ordners in MB (rekursiv)."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = Path(root) / f
            try:
                total += fp.stat().st_size
            except FileNotFoundError:
                pass  # falls Datei währenddessen gelöscht wird
    return total / (1024 * 1024)


def load_chunks_info(profile_name: str):
    """Lädt die Chunks-Pickle und liefert Kennzahlen für die Statistiken."""
    pkl = EXPERIMENTS_DIR / f"chunks_{profile_name}.pkl"
    if not pkl.exists():
        raise FileNotFoundError(f"Fehlt: {pkl}")
    with open(pkl, "rb") as f:
        docs = pickle.load(f)
    n_chunks = len(docs)
    n_files = len({d.metadata.get("source_path") for d in docs})
    avg_tokens = mean(d.metadata.get("n_tokens", 0) for d in docs) if n_chunks else 0.0
    return n_files, n_chunks, avg_tokens


def read_vectorstore_count(vs_dir: Path, collection_name: str) -> int:
    """Öffnet bestehenden Chroma-Index und liest die gespeicherten Vektoren."""
    if not vs_dir.exists():
        return 0
    vs = Chroma(
        collection_name=collection_name,
        embedding_function=None,         # zum Lesen nicht nötig
        persist_directory=str(vs_dir),
    )
    try:
        return vs._collection.count()
    except Exception:
        return 0


def main():
    for cs, ov in CHUNK_PROFILES:
        profile = f"c{cs}_o{ov}"
        run_name = make_run_name("openai", cs, ov)

        run_dir = EXPERIMENTS_DIR / run_name
        vs_dir = run_dir / "vector_db"

        print(f"\n[INFO] Sammle Build-Statistiken für {run_name} …")

        # 1) Chunks-Kennzahlen aus Pickle
        n_files, n_chunks_total, avg_tokens_per_chunk = load_chunks_info(profile)
        # 2) Vectorstore-Count
        vs_count = read_vectorstore_count(vs_dir, run_name)
        # 3) Ordnergröße
        db_size = folder_size_mb(vs_dir)

        meta = {
            "embedding": EMBED_MODEL_NAME,
            "chunk_size": cs,
            "overlap": ov,
            "n_files": n_files,
            "n_chunks_total": n_chunks_total,
            "avg_tokens_per_chunk": round(avg_tokens_per_chunk, 2),
            "db_size_mb": round(db_size, 2),
            "vector_count_in_db": int(vs_count),
            "count_matches_chunks": bool(vs_count == n_chunks_total),
        }

        run_dir.mkdir(parents=True, exist_ok=True)
        out = run_dir / "build_meta.json"
        with out.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        print(f"[INFO] build_meta.json geschrieben: {out}")
        if not meta["count_matches_chunks"]:
            print(f"[WARN] Count-Check: Vectorstore({vs_count}) != Chunks({n_chunks_total})")


if __name__ == "__main__":
    main()
