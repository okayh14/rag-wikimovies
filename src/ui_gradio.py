# src/ui_gradio.py
from pathlib import Path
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

# Chroma laden
vectorstore = Chroma(
    persist_directory=str(VECTORSTORE_DIR),
    embedding_function=embeddings,
)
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

def answer_question(query: str) -> str:
    out = qa_chain.invoke(query)  # <- statt .run()
    # je nach LangChain-Version liefert invoke ein dict mit "result"
    return out["result"] if isinstance(out, dict) and "result" in out else out

demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(label="Frage zur Filmdatenbank"),
    outputs=gr.Textbox(label="Antwort"),
    title="Film-RAG Demo",
    description=f"Retriever: {RUN_NAME} (Top-k={TOP_K})",
)

if __name__ == "__main__":
    demo.launch()  # lokal


