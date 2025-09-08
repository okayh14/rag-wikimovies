from pathlib import Path
import os
import gradio as gr
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from src.embeddings import get_openai_embeddings
from src.config import EXPERIMENTS_DIR, EMBED_MODEL_NAME, TOP_K
from src.utils import make_run_name
from langchain_chroma import Chroma  

# -------- Einstellungen --------
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RUN_NAME = make_run_name("openai", CHUNK_SIZE, CHUNK_OVERLAP)
VECTORSTORE_DIR = EXPERIMENTS_DIR / RUN_NAME / "vector_db"

# Sanity check: existiert der Vectorstore?
if not VECTORSTORE_DIR.exists():
    raise FileNotFoundError(
        f"Chroma-Vectorstore nicht gefunden: {VECTORSTORE_DIR}\n"
        f"-> Bitte zuerst bauen:  python -m src.build_vectorstores\n"
        f"   (Achte darauf, dass ({CHUNK_SIZE}, {CHUNK_OVERLAP}) in CHUNK_PROFILES steht.)"
    )

# Embeddings-Objekt (identisch zum Build)
embeddings = get_openai_embeddings(EMBED_MODEL_NAME)

# Debug: Embedding-Modell prüfen
print(f"[DEBUG] EMBED_MODEL_NAME aus config: {EMBED_MODEL_NAME}")
print(f"[DEBUG] Tatsächliches Embedding-Modell: {embeddings.model}")

# Debug: API-Key prüfen (nur die ersten/letzten Zeichen)
api_key = os.getenv('OPENAI_API_KEY', 'NOT_SET')
if api_key != 'NOT_SET':
    print(f"[DEBUG] API-Key gesetzt: {api_key[:8]}...{api_key[-4:]}")
else:
    print(f"[DEBUG] API-Key: {api_key}")

# Chroma laden mit korrektem Collection-Namen
vectorstore = Chroma(
    collection_name=RUN_NAME,  # <- Das war das Problem!
    persist_directory=str(VECTORSTORE_DIR),
    embedding_function=embeddings,
)

# Debug: Vectorstore prüfen
try:
    count = vectorstore._collection.count()
    print(f"[DEBUG] Vectorstore enthält {count} Dokumente")
    if count == 0:
        print("[ERROR] Vectorstore ist leer!")
except Exception as e:
    print(f"[ERROR] Kann Vectorstore nicht lesen: {e}")

retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

# Prompt: nur aus Kontext, Sprache der Frage beibehalten
system_prompt = """Du bist ein Film-Experte.
Beantworte die Nutzerfrage ausschließlich mit dem bereitgestellten Kontext.
Wenn du die Antwort nicht im Kontext findest, sage: 'Ich weiß es nicht'.
Antworte in der gleichen Sprache, in der die Frage gestellt wurde.

Kontext:
{context}

Frage:
{question}
"""

prompt = PromptTemplate(template=system_prompt, input_variables=["context", "question"])

# LLM
llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

# Retrieval-QA-Kette
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
)

def answer_question(query: str) -> tuple[str, str]:
    print(f"\n[DEBUG] Query: {query}")
    
    # Test 1: Retriever direkt testen
    try:
        docs = retriever.get_relevant_documents(query)
        print(f"[DEBUG] Retrieved {len(docs)} documents")
        
        sources_info = []
        for i, doc in enumerate(docs):
            title = doc.metadata.get('title', 'NO TITLE')
            movie_id = doc.metadata.get('movie_id', 'NO ID')
            chunk_id = doc.metadata.get('chunk_id', 'NO CHUNK_ID')
            content_preview = doc.page_content[:150]
            
            print(f"[DEBUG] Doc {i}:")
            print(f"  - Title: {title}")
            print(f"  - Movie ID: {movie_id}")
            print(f"  - Chunk ID: {chunk_id}")
            print(f"  - Content preview: {content_preview}...")
            
            sources_info.append({
                'title': title,
                'movie_id': movie_id,
                'chunk_id': chunk_id,
                'content': content_preview
            })
            
        if not docs:
            return "FEHLER: Keine Dokumente gefunden!", ""
            
    except Exception as e:
        return f"FEHLER beim Retrieval: {e}", ""
    
    # Test 2: Normale QA-Chain (nur wenn Docs gefunden)
    try:
        out = qa_chain.invoke(query)
        result = out["result"] if isinstance(out, dict) and "result" in out else out
        
        # Nur die reine Antwort ohne jegliche Formatierung
        clean_answer = result.replace("**", "").replace("*", "").strip()
        
        # Separate Quellen-Info als einfacher Text
        sources_text = ""
        for i, source in enumerate(sources_info, 1):
            sources_text += f"Quelle {i}: {source['title']} (ID: {source['movie_id']}, Chunk: {source['chunk_id']})\n"
            sources_text += f"Inhalt: {source['content']}...\n\n"
        
        return clean_answer, sources_text.strip()
        
    except Exception as e:
        return f"FEHLER bei QA-Chain: {e}", ""

demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(label="Frage zur Filmdatenbank", placeholder="z.B. Wann wurde Titanic gedreht?"),
    outputs=[
        gr.Textbox(label="Antwort", lines=3),
        gr.Textbox(label="Verwendete Quellen", lines=12)
    ],
    title="Film-RAG Demo mit separaten Quellen",
    description=f"Retriever: {RUN_NAME} (Top-k={TOP_K}) - Antwort und Quellen getrennt angezeigt",
)

if __name__ == "__main__":
    demo.launch()  # lokal