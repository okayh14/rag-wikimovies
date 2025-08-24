# src/chunking.py

from __future__ import annotations
from pathlib import Path
import re
import random
from typing import List, Tuple, Dict, Any
import tiktoken
from langchain.schema import Document
from src.config import KNOWLEDGE_BASE_DIR, CHUNK_PROFILES

# --- Tokenizer (einmalig laden) ---
_ENC = None
def get_tokenizer():
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("cl100k_base")
    return _ENC

def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text or ""))

# --- sehr einfacher Frontmatter-Parser ---
_YAML_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

def load_markdown(path: Path) -> tuple[Dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    meta: Dict[str, Any] = {}
    body = text
    m = _YAML_RE.match(text)
    if m:
        yaml_block = m.group(1)
        body = text[m.end():]
        for line in yaml_block.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip() or None
    # Defaults
    meta.setdefault("movie_id", "")
    meta.setdefault("title", "")
    meta.setdefault("doc_type", "movie")
    return meta, body.strip()

# --- super schlichtes tokenbasiertes Chunking mit Overlap ---
def chunk_text_tokens(text: str, chunk_size: int, overlap: int) -> List[str]:
    enc = get_tokenizer()
    toks = enc.encode(text or "")
    chunks: List[str] = []
    if not toks:
        return chunks

    step = max(1, chunk_size - overlap)
    for start in range(0, len(toks), step):
        end = min(start + chunk_size, len(toks))
        piece = enc.decode(toks[start:end])
        if piece.strip():
            chunks.append(piece)
        if end == len(toks):
            break
    return chunks

def build_documents_for_file(path: Path, chunk_size: int, overlap: int) -> List[Document]:
    meta, body = load_markdown(path)
    pieces = chunk_text_tokens(body, chunk_size, overlap)
    docs: List[Document] = []
    for i, txt in enumerate(pieces):
        docs.append(
            Document(
                page_content=txt,
                metadata={
                    "movie_id": meta.get("movie_id", ""),
                    "title": meta.get("title", ""),
                    "doc_type": meta.get("doc_type", "movie"),
                    "source_path": str(path),
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "chunk_id": i,
                    "n_tokens": count_tokens(txt),
                },
            )
        )
    return docs

def sample_kb_files(n: int = 5) -> List[Path]:
    kb = KNOWLEDGE_BASE_DIR / "movies"
    files = list(kb.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"Keine .md Dateien in {kb}")
    n = min(n, len(files))
    return random.sample(files, n)

def get_chunk_profiles() -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for cs, ov in CHUNK_PROFILES:
        cs, ov = int(cs), int(ov)
        assert 0 <= ov < cs, f"Ungültiges Profil: {(cs, ov)}"
        out.append((cs, ov))
    return out
