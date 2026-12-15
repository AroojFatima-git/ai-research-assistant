"""FastAPI backend for the AI Research Assistant.

Run: uvicorn backend.main:app --reload
The Streamlit frontend can call these endpoints, or use src.rag directly.
"""
from fastapi import FastAPI
from pydantic import BaseModel

from src.rag import Chunk, answer, compare_documents, generate_report, summarize

app = FastAPI(title="AI Research Assistant API")


class ChunkIn(BaseModel):
    text: str
    source: str = "document"
    page: int = 1


class AskIn(BaseModel):
    question: str
    chunks: list[ChunkIn]
    use_llm: bool = False


class CompareIn(BaseModel):
    chunks_a: list[ChunkIn]
    chunks_b: list[ChunkIn]
    name_a: str = "Document A"
    name_b: str = "Document B"


def _to_chunks(items):
    return [Chunk(i.text, i.source, i.page) for i in items]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(item: AskIn):
    text, sources = answer(item.question, _to_chunks(item.chunks), use_llm=item.use_llm)
    return {"question": item.question, "answer": text, "sources": sources}


@app.post("/summarize")
def summarize_endpoint(chunks: list[ChunkIn]):
    return {"summary": summarize(_to_chunks(chunks))}


@app.post("/compare")
def compare(item: CompareIn):
    return compare_documents(_to_chunks(item.chunks_a), _to_chunks(item.chunks_b),
                             item.name_a, item.name_b)


@app.post("/report")
def report(chunks: list[ChunkIn]):
    return {"report_markdown": generate_report(_to_chunks(chunks))}
