# src/config.py

from pathlib import Path
import random
import numpy as np
import torch

# =========================
#  Basis-Pfade
# =========================

# Automatisch Projekt-Root finden (Ordner, in dem src/ liegt)
BASE_DIR = Path(__file__).resolve().parent.parent

# Datenordner
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Knowledge Base & Vector Store
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# Ergebnisse & Plots
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
EXPERIMENTS_DIR = BASE_DIR / "experiments" / "runs"

# Evaluationsfragen (Goldstandard)
EVAL_QUESTIONS_FILE = DATA_DIR / "eval_questions.json"

# =========================
#  Globale Parameter
# =========================

# Hugging Face Dataset & Version
DATASET_NAME = "wikimovies"
DATASET_VERSION = "1.0.0"

# Retrieval-Konfiguration
TOP_K = 3  # Top-k Retrieval
NORMALIZE_SCORES = False  # Score-Normalisierung ausschalten (vergleichbar zwischen Runs)

# Chunking-Profile (aus Analyse abgeleitet)
CHUNK_PROFILES = [
    (500, 50),     # A_many: Ø ~3 Chunks pro Dokument
    (1000, 100),   # B_few: Ø ~2 Chunks pro Dokument
    (1800, 180),   # C_one: Ø ~1 Chunk pro Dokument
]

# Nur ein Embedder (fester Vergleich)
EMBEDDING_MODELS = ["openai"]      # OpenAIEmbeddings

# OpenAI Embedding-Modell festlegen (kleiner Index, schnell undgünstig)
EMBED_MODEL_NAME = "text-embedding-3-small" 

# =========================
#  Seed-Setter
# =========================

def set_seeds(seed: int = 42):
    """
    Setzt Seeds für Python, NumPy und PyTorch,
    um reproduzierbare Ergebnisse zu garantieren.
    """
    # Python-Standard
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch (CPU und GPU)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # für Multi-GPU

    # Zusätzliche PyTorch-Einstellungen für volle Deterministik
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"[INFO] Seeds gesetzt auf {seed}")
