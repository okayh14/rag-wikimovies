# src/preprocess_wikimovies.py

import pandas as pd
import numpy as np
import json, ast, re
from pathlib import Path
from collections import Counter

RAW_PATH = Path("data/raw/wikimovies_kb.parquet")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ---------- Parser & Extraktoren ----------

def parse_table_data(x):
    """table_data -> dict (dict passthrough, JSON-String, Python-Literal; sonst {})."""
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        s = x.strip()
        try:
            return json.loads(s)             # JSON
        except Exception:
            pass
        try:
            return ast.literal_eval(s)       # Python literal
        except Exception:
            return {}
    return {}

def parse_info_text(x):
    """info -> sauberer Fließtext (Liste joinen; String-Liste parsen; sonst trimmen)."""
    if isinstance(x, str):
        s = x.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
            try:
                val = json.loads(s)
                if isinstance(val, list):
                    return " ".join(str(t) for t in val)
            except Exception:
                try:
                    val = ast.literal_eval(s)
                    if isinstance(val, list):
                        return " ".join(str(t) for t in val)
                except Exception:
                    pass
        return s
    if isinstance(x, list):
        return " ".join(str(t) for t in x)
    return ""

def extract_director(d):
    """Hole Director aus typischen Keys."""
    for key in ["Directed by", "Director"]:
        if isinstance(d, dict) and key in d and d[key]:
            return str(d[key]).strip()
    return ""

def extract_listish(val):
    """
    Vereinheitlicht beliebige Darstellungen (Liste/Dict/String) zu List[str].
    Nutzt gängige Trenner & parst ggf. JSON/Python-Listen.
    """
    if isinstance(val, list):
        out = []
        for item in val:
            if isinstance(item, dict):
                for name_key in ["name", "actor", "value", "text"]:
                    if name_key in item and str(item[name_key]).strip():
                        out.append(str(item[name_key]).strip()); break
                else:
                    s = str(item).strip()
                    if s: out.append(s)
            else:
                s = str(item).strip()
                if s: out.append(s)
        return out

    if isinstance(val, dict):
        out = []
        for v in val.values():
            out.extend(extract_listish(v))
        return out

    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
            try:
                parsed = json.loads(s);  return extract_listish(parsed)
            except Exception:
                try:
                    parsed = ast.literal_eval(s);  return extract_listish(parsed)
                except Exception:
                    pass
        parts = re.split(r"[;,/|•·]| and | & ", s)
        return [p.strip() for p in parts if p.strip()]

    return []

def extract_cast(d):
    """Finde Cast-ähnliche Felder (case-insensitive, Teiltreffer) und dedupliziere."""
    if not isinstance(d, dict):
        return []
    candidates = []
    for k, v in d.items():
        kl = str(k).lower()
        if any(token in kl for token in ["starr", "cast", "stars", "mitwirk", "besetz", "主演"]):
            candidates.extend(extract_listish(v))
    seen, out = set(), []
    for name in candidates:
        n = name.strip()
        if n and n.lower() not in seen:
            seen.add(n.lower()); out.append(n)
    return out

# Robuste Normalisierung für cast -> IMMER list[str]
def ensure_list(x):
    if isinstance(x, list):
        return [str(i).strip() for i in x if str(i).strip()]
    if isinstance(x, np.ndarray):
        return [str(i).strip() for i in x.tolist() if str(i).strip()]
    if isinstance(x, str):
        try:
            val = ast.literal_eval(x)
            if isinstance(val, list):
                return [str(i).strip() for i in val if str(i).strip()]
        except Exception:
            return [x.strip()] if x.strip() else []
    return []


# ---------- Pipeline ----------

def main():
    print("[INFO] Lade Raw-Dataset…")
    df = pd.read_parquet(RAW_PATH)  # Raw kommt wie erzeugt; Engine egal

    # 1) relevante Spalten
    df_reduced = df[["imdb_id", "title", "year", "table_data", "info"]].copy()

    # 2) normalisieren
    df_reduced["table_data_norm"] = df_reduced["table_data"].apply(parse_table_data)
    df_reduced["info_text"]       = df_reduced["info"].apply(parse_info_text)

    # Debug: Key-Überblick
    key_counts = Counter()
    for dct in df_reduced["table_data_norm"]:
        if isinstance(dct, dict): key_counts.update(dct.keys())
    print("[DEBUG] häufigste Keys (Top 10):", [kv[0] for kv in key_counts.most_common(10)])

    # 3) Felder extrahieren
    df_reduced["director"] = df_reduced["table_data_norm"].apply(extract_director)
    df_reduced["cast"]     = df_reduced["table_data_norm"].apply(extract_cast)
    df_reduced["plot"]     = df_reduced["info_text"].fillna("").str.strip()

    # 4) Jahr säubern
    def to_int_or_na(y):
        try: return int(y)
        except Exception: return pd.NA
    df_reduced["year_int"] = df_reduced["year"].apply(to_int_or_na)

    # 5) finales Schema + harte Normalisierung von cast
    df_clean = pd.DataFrame({
        "movie_id": df_reduced["imdb_id"].astype(str).str.strip(),
        "title":    df_reduced["title"].astype(str).str.strip(),
        "year":     df_reduced["year_int"],
        "director": df_reduced["director"].astype(str).str.strip(),
        "cast":     df_reduced["cast"].apply(ensure_list),
        "plot":     df_reduced["plot"].astype(str).str.strip(),
    }).drop_duplicates(subset=["movie_id"], keep="first").reset_index(drop=True)

    # 6) Safety-Checks
    cast_types = df_clean["cast"].apply(type).value_counts().to_dict()
    print("[DEBUG] Typen in 'cast':", cast_types)
    cast_ratio = df_clean["cast"].apply(lambda x: isinstance(x, list) and len(x) > 0).mean()
    print(f"[DEBUG] cast_nonempty_ratio (vor Speichern): {cast_ratio:.2%}")
    assert all(isinstance(x, list) for x in df_clean["cast"]), "Cast enthält Nicht-Listen!"

    # 7) Speichern (PyArrow erzwingen)
    out_parquet = PROCESSED_DIR / "wikimovies_clean.parquet"
    df_clean.to_parquet(out_parquet, index=False, engine="pyarrow")
    print(f"[INFO] Gespeichert: {out_parquet}")

    out_jsonl = PROCESSED_DIR / "wikimovies_clean.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in df_clean.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[INFO] Gespeichert: {out_jsonl}")


if __name__ == "__main__":
    main()
