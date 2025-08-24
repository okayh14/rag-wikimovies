# src/healthcheck_openai.py
from __future__ import annotations
import sys
from time import perf_counter

from dotenv import load_dotenv
from src.embeddings import get_openai_embeddings, describe_embeddings

def main():
    load_dotenv()

    try:
        emb = get_openai_embeddings()
        print("[INFO]", describe_embeddings(emb))
        t0 = perf_counter()
        vec = emb.embed_query("ping")  # kleiner Test
        dt = (perf_counter() - t0) * 1000
        print(f"[OK] Einbettung erfolgreich: dim={len(vec)} | {dt:.1f} ms")
        sys.exit(0)
    except Exception as e:
        print("[ERROR] OpenAI-Healthcheck fehlgeschlagen:", repr(e))
        print("  Prüfe: OPENAI_API_KEY in .env gesetzt? Internetzugang? Modellname korrekt?")
        sys.exit(1)

if __name__ == "__main__":
    main()
