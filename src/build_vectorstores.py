# src/build_vectorstores.py

from __future__ import annotations
from pathlib import Path
import time, math, shutil, pickle
from typing import List

from langchain_community.vectorstores import Chroma
from langchain.schema import Document
import tiktoken  # schnelles Tokenzählen

from src.config import CHUNK_PROFILES, EXPERIMENTS_DIR, EMBED_MODEL_NAME
from src.embeddings import get_openai_embeddings
from src.utils import make_run_name


# --------- Einstellungen für sicheres Batching ----------
TOKEN_BUDGET_PER_REQUEST = 200_000   # unter 300k bleiben
MAX_DOCS_PER_BATCH       = 256       # zusätzl. Kappung pro Batch (praktisch)
RETRY_MAX                = 5         # einfache Retry-Logik bei API-Fehlern
RETRY_BACKOFF_SEC        = 2.0       # exponentiell


# ---- Hilfsfunktion: Chunks-Datei laden ----
def load_chunks(profile_name: str) -> List[Document]:
    chunk_file = EXPERIMENTS_DIR / f"chunks_{profile_name}.pkl"
    if not chunk_file.exists():
        raise FileNotFoundError(f"Chunks-Datei fehlt: {chunk_file}")
    with open(chunk_file, "rb") as f:
        return pickle.load(f)


# ---- Token-Schätzer für Document-Liste ----
_enc = tiktoken.get_encoding("cl100k_base")

def count_tokens_text(text: str) -> int:
    return len(_enc.encode(text or ""))

def make_token_buckets(docs: List[Document]) -> List[List[Document]]:
    """
    Packt Documents in Batches, die das Tokenbudget nicht überschreiten.
    Zusätzlich wird die Dokumentanzahl pro Batch gekappt.
    """
    buckets: List[List[Document]] = []
    curr: List[Document] = []
    curr_tokens = 0

    for d in docs:
        t = count_tokens_text(d.page_content)
        # Falls ein einzelnes Doc schon größer als Budget ist, packen wir es solo in einen Batch
        if t >= TOKEN_BUDGET_PER_REQUEST:
            if curr:
                buckets.append(curr)
                curr, curr_tokens = [], 0
            buckets.append([d])
            continue

        # Prüfe, ob d noch in den aktuellen Batch passt
        if (curr_tokens + t > TOKEN_BUDGET_PER_REQUEST) or (len(curr) >= MAX_DOCS_PER_BATCH):
            buckets.append(curr)
            curr, curr_tokens = [d], t
        else:
            curr.append(d)
            curr_tokens += t

    if curr:
        buckets.append(curr)

    return buckets


def main():
    embeddings = get_openai_embeddings(EMBED_MODEL_NAME)

    for cs, ov in CHUNK_PROFILES:
        profile_name = f"c{cs}_o{ov}"
        run_name = make_run_name("openai", cs, ov)

        print(f"\n[INFO] Baue Vectorstore für Profil {profile_name} ...")

        # Chunks laden
        docs = load_chunks(profile_name)
        print(f"[INFO] {len(docs)} Chunks geladen.")

        # Zielordner
        run_dir = EXPERIMENTS_DIR / run_name
        vs_dir = run_dir / "vector_db"

        # alten Vectorstore entfernen für sauberen Neuaufbau
        if vs_dir.exists():
            print(f"[WARN] Lösche alten Vectorstore: {vs_dir}")
            shutil.rmtree(vs_dir)

        # Leere Collection erstellen (noch nichts hinzufügen)
        vs = Chroma(
            collection_name=run_name,
            embedding_function=embeddings,
            persist_directory=str(vs_dir),
        )

        # Batches bilden nach Tokenbudget
        buckets = make_token_buckets(docs)
        print(f"[INFO] Erzeuge {len(buckets)} Batches (Budget {TOKEN_BUDGET_PER_REQUEST} Tokens, "
              f"max {MAX_DOCS_PER_BATCH} Docs/Batch)")

        start = time.time()
        added_total = 0

        for i, batch in enumerate(buckets, 1):
            # Retry-Loop (einfach gehalten)
            for attempt in range(RETRY_MAX):
                try:
                    vs.add_documents(batch)        # <--- hier werden Embeddings erzeugt
                    added_total += len(batch)
                    break
                except Exception as e:
                    wait = RETRY_BACKOFF_SEC * (2 ** attempt)
                    print(f"[WARN] Batch {i}/{len(buckets)} fehlgeschlagen (Versuch {attempt+1}/{RETRY_MAX}): {e}")
                    print(f"       Warte {wait:.1f}s und versuche erneut …")
                    time.sleep(wait)
            else:
                # nur erreicht, wenn RETRY_MAX Versuche alle fehlschlagen
                raise RuntimeError(f"Abbruch: Batch {i} konnte nach {RETRY_MAX} Versuchen nicht eingebettet werden.")

            # Zwischenpersistenz (falls Lauf abbricht, bleibt Fortschritt erhalten)
            if i % 5 == 0 or i == len(buckets):
                vs.persist()
                print(f"[INFO] Progress: Batch {i}/{len(buckets)} | hinzugefügt: {added_total} Docs")

        dur = time.time() - start

        # Sanity-Check
        count = vs._collection.count()
        print(f"[INFO] Profil {profile_name}: {count} Vektoren gespeichert in {dur:.1f}s")

    print("\n[INFO] Alle Vectorstores erfolgreich gebaut.")


if __name__ == "__main__":
    main()


