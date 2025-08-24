# RAG Wikimovies – Demo (Chunk-Profil 500/50)

RAG-Demo über Wikimovies. Bestes Chunk-Profil aus der Kalibrierung: **c500_o50** (Top-k=3).

# Reproduce Instructions – RAG Wikimovies (Multi‑Seed, alle Chunk-Profile)

Diese Anleitung baut das Projekt **vollständig nach** und führt **direkt eine Multi‑Seed‑Evaluation** über **alle** in `config.CHUNK_PROFILES` definierten Chunk-Profile aus.  
Es werden **3 Seeds** (Beispiel: `42,123,2024`) benutzt:

---

## [MUSS] 0) Umgebung & Key

```bash
pip install -r requirements.txt
```

OpenAI API-Key setzen:  
Lege im Projekt-Root eine `.env`-Datei an mit folgendem Inhalt:

```
OPENAI_API_KEY=dein_api_key
```

(Optionaler Check: `python -m src.healthcheck_openai`)

---

## [MUSS] 1) Raw-Daten laden

```bash
python -m src.load_datasets
```

legt `data/raw/*.parquet` an.

---

## [MUSS] 2) Preprocessing (sauberer Film-Korpus)

```bash
python -m src.preprocess_wikimovies
```

erzeugt `data/processed/wikimovies_clean.parquet|jsonl`.

---

## [OPTIONAL, empfohlen] 3) KB-Markdowns bauen (Nachvollziehbarkeit/Debug)

```bash
python -m src.build_kb_files
```

schreibt `knowledge_base/movies/*.md`.

---

## [OPTIONAL] 4) Chunk-Profil-Vorschlag berechnen

```bash
python -m src.choose_chunk_profiles
```

schreibt `results/chunk_profile_suggestion.json` (nur nötig, wenn man **eigene** Profile finden will; für Reproduktion kannst du diesen Schritt überspringen, da die Profile in `config.CHUNK_PROFILES` bereits festgelegt sind).

---

## [OPTIONAL] 5) Chunk-Sanity-Check (Stichprobe)

```bash
python -m src.chunk_sanity
```

---

## [MUSS] 6) Chunks für alle Profile bauen

```bash
python -m src.build_chunks
```

erzeugt pro Profil `experiments/runs/chunks_cXXX_oYYY.pkl` gemäß `config.CHUNK_PROFILES`.

---

## [MUSS] 7) Vectorstores bauen (Embeddings)

```bash
python -m src.build_vectorstores
```

legt je Profil `experiments/runs/run_openai_cXXX_oYYY/vector_db/` an.  
(Nutzt OpenAI-Embeddings → Key nötig.)

---

## [MUSS] 8) Multi‑Seed Pipeline (Eval‑Sets **und** Evaluation in einem Rutsch)

```bash
python -m src.run_multi_seed --seeds 42,123,2024 --n 500 --runs all --log-details
```

Erzeugt für **jeden Seed** ein Evaluationsset und evaluiert **alle** Chunk-Profile aus `config.CHUNK_PROFILES`:
- `data/processed/eval_set_seed42.jsonl`, `...seed123.jsonl`, `...seed2024.jsonl`
- `results/metrics.csv` (Einzelläufe, alle Seeds/Profiles)
- `results/metrics_agg.csv` (**aggregiert**: mean/std pro Run über Seeds)

> Hinweis: Du kannst `--seeds` und `--n` beliebig anpassen.

---

## [OPTIONAL] 9) Build-Statistiken sammeln

```bash
python -m src.collect_build_stats
```

schreibt pro Run `experiments/runs/run_openai_c.../build_meta.json` (Anzahl Vektoren, DB-Größe etc.).

---

## [MUSS] 10) UI starten (nutzt bestes Profil; in deinem Skript 500/50)

```bash
python -m src.ui_gradio
```

Startet die Gradio-Oberfläche lokal (Standard: `http://127.0.0.1:7860`).  
Das UI verwendet das in `src/ui_gradio.py` konfigurierte Profil (standardmäßig `c500_o50`) und `TOP_K` aus `config.py`.

## Wichtige Pfade

- **Evaluationsfragen:** `data/processed/eval_set.parquet`
- **Bester Vectorstore:** `experiments/runs/run_openai_c500_o50/vector_db`


## Notizen

- Chunk-Profile aus `choose_chunk_profiles.py` kalibriert.
- Metrik: Recall@3. Best run: **c500_o50**.
- UI-Prompt zwingt: *nur aus Kontext antworten*.