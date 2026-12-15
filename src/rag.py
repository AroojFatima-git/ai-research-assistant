"""AI Research Assistant core: PDF extraction, chunking, retrieval, Q&A with
page citations, summarization, document comparison, conversation history and
research-report export.

Dependency-free fallback: retrieval/summarization/comparison work with the
standard library only. PyMuPDF is needed for PDF extraction, scikit-learn
improves retrieval (TF-IDF), and an LLM is used only when an API key is
configured through environment variables (see .env.example).
"""
import json
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

STOPWORDS = set(
    "the a an and or of to in is are was were for on with as by at from this that "
    "it be has have had not but what which who whom how when where why can do does".split()
)


@dataclass
class Chunk:
    text: str
    source: str
    page: int


def chunk_text(text, source="document", page=1, size=800, overlap=120):
    """Split text into overlapping word chunks (default ~800 words)."""
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        part = " ".join(words[i:i + size]).strip()
        if part:
            chunks.append(Chunk(part, source, page))
        if i + size >= len(words):
            break
    return chunks


def extract_pdf(path, source_name=None):
    """Extract page-wise chunks from a PDF using PyMuPDF."""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz  # older PyMuPDF
        except ImportError as exc:
            raise RuntimeError(
                "PDF extraction ke liye PyMuPDF install karein: pip install PyMuPDF"
            ) from exc
    doc = fitz.open(path)
    chunks = []
    for i, page in enumerate(doc, 1):
        chunks.extend(chunk_text(page.get_text(), source_name or str(path), i))
    return chunks


def extract_pdfs(paths):
    """Extract chunks from multiple PDFs; returns (chunks, per-file counts)."""
    all_chunks, counts = [], {}
    for path in paths:
        name = os.path.basename(str(path))
        file_chunks = extract_pdf(path, source_name=name)
        counts[name] = len(file_chunks)
        all_chunks.extend(file_chunks)
    return all_chunks, counts


def _keywords(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2]


def retrieve(question, chunks, top_k=3):
    """Semantic-style search: TF-IDF cosine similarity when scikit-learn is
    available, otherwise keyword-overlap scoring. Returns [(chunk, score)]."""
    if not chunks:
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        texts = [c.text for c in chunks]
        matrix = TfidfVectorizer(stop_words="english").fit_transform(texts + [question])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        order = scores.argsort()[::-1][:top_k]
        return [(chunks[i], float(scores[i])) for i in order if scores[i] > 0]
    except ImportError:
        q = set(_keywords(question))
        if not q:
            return []
        scored = []
        for c in chunks:
            words = set(_keywords(c.text))
            score = len(q & words) / len(q)
            if score:
                scored.append((c, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


# Alias: semantic search over the uploaded documents.
semantic_search = retrieve


def llm_answer(question, hits):
    """Optional LLM answer via an OpenAI-compatible API.

    Returns None when no API key is configured, so callers fall back to the
    extractive answer. Configure with environment variables:
      LLM_API_KEY (or OPENAI_API_KEY), LLM_MODEL, LLM_API_BASE (optional).
    """
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key or not hits:
        return None
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    base = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1").rstrip("/")
    context = "\n\n".join(
        f"[{c.source}, page {c.page}] {c.text}" for c, _ in hits
    )
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer only from the provided document "
             "excerpts. Cite the source file and page number for every claim. "
             "If the excerpts do not contain the answer, say so."},
            {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0.2,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/chat/completions", data=payload,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def answer(question, chunks, use_llm=False, top_k=3):
    """Answer a question from the documents, with page citations.

    Returns (answer_text, sources) where sources are 'file - page N' strings.
    """
    hits = retrieve(question, chunks, top_k=top_k)
    if not hits:
        return "Uploaded documents mein is sawal ka relevant jawab nahi mila.", []
    sources = [f"{c.source} - page {c.page}" for c, _ in hits]
    if use_llm:
        generated = llm_answer(question, hits)
        if generated:
            return generated, sources
    text = "\n\n".join(f"{c.text} [{c.source}, page {c.page}]" for c, _ in hits)
    return text, sources


def summarize(chunks, max_sentences=5):
    """Extractive summary: highest keyword-density sentences, in order."""
    text = " ".join(c.text for c in chunks)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 30]
    if not sentences:
        return text[:500]
    freq = Counter(_keywords(text))
    scored = sorted(
        enumerate(sentences),
        key=lambda pair: sum(freq[w] for w in _keywords(pair[1])) / max(1, len(pair[1].split())),
        reverse=True,
    )[:max_sentences]
    return " ".join(s for _, s in sorted(scored))


def compare_documents(chunks_a, chunks_b, name_a="Document A", name_b="Document B"):
    """Compare two documents: shared/distinctive keywords and summaries."""
    def top_keywords(chunks, n=15):
        counter = Counter()
        for c in chunks:
            counter.update(_keywords(c.text))
        return counter

    counter_a, counter_b = top_keywords(chunks_a), top_keywords(chunks_b)
    words_a = {w for w, _ in counter_a.most_common(50)}
    words_b = {w for w, _ in counter_b.most_common(50)}
    return {
        "document_a": name_a,
        "document_b": name_b,
        "common_keywords": sorted(words_a & words_b),
        "only_in_a": sorted(words_a - words_b),
        "only_in_b": sorted(words_b - words_a),
        "summary_a": summarize(chunks_a, 3),
        "summary_b": summarize(chunks_b, 3),
        "chunks_a": len(chunks_a),
        "chunks_b": len(chunks_b),
    }


@dataclass
class ConversationHistory:
    """Simple in-memory Q&A history for one session."""
    entries: list = field(default_factory=list)

    def add(self, question, answer_text, sources=None):
        self.entries.append(
            {"question": question, "answer": answer_text, "sources": sources or []}
        )

    def clear(self):
        self.entries.clear()

    def to_markdown(self):
        lines = []
        for i, e in enumerate(self.entries, 1):
            lines.append(f"**Q{i}: {e['question']}**\n\n{e['answer']}")
            if e["sources"]:
                lines.append("\nSources: " + ", ".join(e["sources"]))
            lines.append("")
        return "\n".join(lines)


def generate_report(chunks, history=None, title="AI Research Report"):
    """Build a markdown research report (also saveable as .txt)."""
    sources = sorted({c.source for c in chunks})
    lines = [
        f"# {title}", "",
        "## Documents", "",
        *[f"- {s}" for s in sources], "",
        "## Summary", "", summarize(chunks, 8), "",
        "## Key terms", "",
        ", ".join(w for w, _ in Counter(
            kw for c in chunks for kw in _keywords(c.text)).most_common(20)), "",
    ]
    if history and history.entries:
        lines += ["## Questions & Answers", "", history.to_markdown()]
    lines += ["## Sources", ""]
    lines += [f"- {c.source}, page {c.page}" for c in chunks[:50]]
    return "\n".join(lines)
