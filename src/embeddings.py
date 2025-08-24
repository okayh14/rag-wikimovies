# src/embeddings.py

from dotenv import load_dotenv
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from src.config import EMBED_MODEL_NAME

# .env automatisch laden (aus Projekt-Root)
load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def get_openai_embeddings(model_name: str = None) -> OpenAIEmbeddings:
    """
    Liefert ein OpenAIEmbeddings-Objekt zurück.
    Nutzt EMBED_MODEL_NAME aus config.py, wenn kein Name übergeben wird.
    """
    name = model_name or EMBED_MODEL_NAME
    return OpenAIEmbeddings(model=name)


def describe_embeddings(e: OpenAIEmbeddings) -> str:
    """
    Gibt eine kurze textuelle Beschreibung zurück (Modellname).
    Achtung: Dimensionszahl bekommst du erst nach einem Embed-Call.
    
    Args:
        e (OpenAIEmbeddings): Embedding-Objekt
    
    Returns:
        str: Beschreibung mit Modellnamen
    """
    model_attr = getattr(e, "model", "<unknown>")
    return f"OpenAIEmbeddings(model={model_attr})"


# Mini-Test
if __name__ == "__main__":
    emb = get_openai_embeddings()
    print("[INFO]", describe_embeddings(emb))

