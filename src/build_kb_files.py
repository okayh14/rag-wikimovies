# src/build_kb_files.py

from pathlib import Path
import re
import json
import random
import numpy as np
import pandas as pd
from src.config import PROCESSED_DATA_DIR, KNOWLEDGE_BASE_DIR

PROCESSED = PROCESSED_DATA_DIR / "wikimovies_clean.parquet"
KB_DIR = KNOWLEDGE_BASE_DIR / "movies"


def slugify(text: str, max_len: int = 80) -> str:
    """Einfaches slugify: Kleinbuchstaben, alphanum + -, mehrere - zusammenfassen, kürzen."""
    text = (text or "").lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", "-", text).strip("-")
    text = re.sub(r"-{2,}", "-", text)
    return text[:max_len] if len(text) > max_len else text


def to_list(x):
    """Sichere Konvertierung: ndarray -> list, list bleibt list, sonst []."""
    if isinstance(x, list):
        return [str(i).strip() for i in x if str(i).strip()]
    if isinstance(x, np.ndarray):
        return [str(i).strip() for i in x.tolist() if str(i).strip()]
    return []


def render_markdown(movie: dict) -> str:
    """
    Erzeugt eine Markdown-Datei mit YAML-Frontmatter + einfachem Body.
    Erwartet Keys: movie_id, title, year, director, cast(list[str]), plot
    """
    movie_id = movie.get("movie_id", "").strip()
    title = movie.get("title", "").strip()
    year = movie.get("year", None)
    director = movie.get("director", "").strip()
    cast = movie.get("cast", []) or []
    plot = movie.get("plot", "").strip()

    # YAML-Frontmatter (movie_id ist wichtig für spätere Evaluation)
    frontmatter = {
        "movie_id": movie_id,
        "title": title,
        "year": int(year) if pd.notna(year) else None,
        "director": director or None,
        "cast": cast if isinstance(cast, list) else [],
        "doc_type": "movie",
    }

    # Body
    h1 = f"# {title}" + (f" ({year})" if pd.notna(year) else "")
    sections = []
    if director:
        sections.append(f"**Director:** {director}")
    if cast:
        sections.append("**Cast:** " + ", ".join(cast))
    sections.append("\n## Plot\n" + (plot if plot else "_No plot available._"))

    body = "\n\n".join(sections)

    # YAML-Frontmatter manuell schreiben (lesbar & robust)
    md = ["---"]
    for k, v in frontmatter.items():
        if isinstance(v, list):
            md.append(f"{k}:")
            for item in v:
                md.append(f"  - {item}")
        else:
            val = "null" if v is None else v
            md.append(f"{k}: {val}")
    md.append("---")
    md.append(h1)
    md.append("")
    md.append(body)
    return "\n".join(md)


def main():
    if not PROCESSED.exists():
        raise FileNotFoundError(f"Processed-Datei nicht gefunden: {PROCESSED}")

    KB_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Lade {PROCESSED} …")
    # Wichtig: pyarrow nutzen
    df = pd.read_parquet(PROCESSED, engine="pyarrow")

    expected_cols = {"movie_id", "title", "year", "director", "cast", "plot"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Fehlende Spalten in df_clean: {missing}")

    # Cast robust in Python-Listen überführen (falls als ndarray eingelesen)
    df["cast"] = df["cast"].apply(to_list)

    # Mini-Check
    cast_ratio = df["cast"].apply(lambda x: isinstance(x, list) and len(x) > 0).mean()
    print(f"[INFO] Anteil Filme mit mindestens 1 Cast-Eintrag: {cast_ratio:.2%}")

    n = len(df)
    print(f"[INFO] {n} Filme werden zu Markdown umgewandelt.")

    written = 0
    for _, row in df.iterrows():
        movie = {
            "movie_id": str(row.get("movie_id", "")).strip(),
            "title": str(row.get("title", "")).strip(),
            "year": row.get("year"),
            "director": str(row.get("director", "")).strip(),
            "cast": row.get("cast"),  # bereits to_list angewendet
            "plot": str(row.get("plot", "")).strip(),
        }

        if not movie["movie_id"]:
            continue

        slug = slugify(movie["title"]) or "untitled"
        filename = f"{movie['movie_id']}_{slug}.md"
        out_path = KB_DIR / filename

        out_path.write_text(render_markdown(movie), encoding="utf-8")
        written += 1

        if written % 5000 == 0:
            print(f"[INFO] {written} Dateien geschrieben …")

    print(f"[INFO] Fertig. {written} Markdown-Dateien in {KB_DIR} erstellt.")

    # Stichprobe (3 Dateien)
    sample_files = list(KB_DIR.glob("*.md"))
    if sample_files:
        print("\n[INFO] Stichprobe (3 Dateien):")
        for p in random.sample(sample_files, k=min(3, len(sample_files))):
            print(f"\n--- {p.name} ---")
            preview = p.read_text(encoding="utf-8").splitlines()[:20]
            for line in preview:
                print(line)


if __name__ == "__main__":
    main()
