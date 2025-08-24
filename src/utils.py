def make_run_name(embedding_name: str, chunk_size: int, chunk_overlap: int) -> str:
    """
    Erstellt einen standardisierten Run-Namen.
    Beispiel: run_minilm_c1000_o200
    """
    # Leerzeichen & Sonderzeichen im Embedding-Namen entfernen/ersetzen
    safe_embedding = embedding_name.lower().replace("-", "").replace("/", "")
    return f"run_{safe_embedding}_c{chunk_size}_o{chunk_overlap}"