# AI Research Assistant – Smart PDF Intelligence

**Domain:** Generative AI / RAG
**Status:** Code-complete. Multiple PDF upload, extraction, chunking,
retrieval/semantic search, Q&A with page citations, summarization, document
comparison, conversation history and markdown/txt research-report export all
work. LLM-generated answers activate when an API key is configured; without
one, answers are extractive excerpts with citations. No API key is included.

## Purpose aur working
User research papers, books aur documents upload karta hai. System har PDF ka
page-wise text extract karke overlapping chunks banata hai, question se sab se
relevant chunks retrieve karta hai, aur source file + page number citation ke
saath jawab deta hai. Do documents ka keyword/summary comparison aur poori
conversation ka research report bhi generate hota hai.

## Technologies
| Technology | Purpose |
|---|---|
| Python | Main programming |
| PyMuPDF | PDF text extraction |
| scikit-learn (TF-IDF) | Retrieval / semantic search (keyword fallback bhi hai) |
| Streamlit | Frontend |
| FastAPI | Backend API |
| LLM (optional, env key) | Generated answers with citations |
| LangChain / Sentence Transformers / FAISS (optional) | Advanced embeddings RAG upgrade path |

## Libraries install
```bash
python -m venv venv
# Windows: venv\Scripts\activate | macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
# Optional advanced: pip install langchain langchain-community sentence-transformers faiss-cpu
```

## Dataset / resources
Apne sample research PDFs use karein, ya Hugging Face Datasets se research
documents lein. Copyrighted PDFs GitHub par upload na karein — `data/*.pdf`
`.gitignore` mein hai.

## Tools kaise use karein
- **VS Code:** project folder kholein, Python interpreter `venv` wala select karein.
- **Streamlit:** `streamlit run app.py` — browser mein upload/chat UI khulega.
- **FastAPI:** `uvicorn backend.main:app --reload`, phir `http://127.0.0.1:8000/docs`
  par interactive API docs milenge.
- **LLM (optional):** `.env.example` copy karke `LLM_API_KEY` set karein
  (shell mein `export LLM_API_KEY=...`), phir UI mein LLM checkbox on karein.

## Step-by-step implementation
1. Environment aur dependencies setup karein (upar commands).
2. `src/rag.py: extract_pdf` PyMuPDF se page-wise text nikalta hai.
3. `chunk_text` text ko ~800 words ke overlapping chunks mein divide karta hai.
4. `retrieve` TF-IDF cosine similarity se relevant chunks dhoondta hai
   (scikit-learn na ho to keyword-overlap fallback).
5. `answer` citations ke saath jawab deta hai; `use_llm=True` aur API key ho
   to LLM sirf retrieved excerpts se jawab generate karta hai.
6. `summarize` extractive summary, `compare_documents` do documents ka
   common/unique keyword comparison karta hai.
7. `ConversationHistory` session ke sawal-jawab rakhta hai aur
   `generate_report` markdown/txt report banata hai.
8. Streamlit tabs: Ask / Summary / Compare / Research report.
9. FastAPI endpoints: `/health`, `/ask`, `/summarize`, `/compare`, `/report`.
10. 20–30 known questions par answer aur page reference manually verify karein.

## Frontend, backend aur AI connection
Streamlit `app.py` PDF upload aur chat UI deta hai → `src/rag.py` extraction,
retrieval aur (optional) LLM call karta hai → jawab citations ke saath wapas
aata hai. Production mein Streamlit FastAPI endpoints ko HTTP request bhej
sakta hai; FastAPI wohi `src.rag` pipeline call karta hai, is liye dono ka
behaviour same rehta hai.

## Run
```bash
streamlit run app.py
uvicorn backend.main:app --reload
```

## Testing
```bash
python -m compileall .
python -m unittest discover -s tests -v
```
Core logic (chunking, retrieval, citations, comparison, history, report)
standard library se test hoti hai; PDF extraction ke liye PyMuPDF chahiye.

## Deployment
Local demo ke liye Streamlit app run karein. Public deployment ke liye
Streamlit Community Cloud ya Hugging Face Spaces par repository connect
karein, `LLM_API_KEY` ko platform ke secrets mein rakhein (kabhi GitHub par
commit na karein), aur `requirements.txt` root mein rakhein.

## GitHub par upload
```bash
git init
git add .
git commit -m "Add AI Research Assistant"
git branch -M main
git remote add origin https://github.com/AroojFatima-git/<repo-name>.git
git push -u origin main
```
Pehle GitHub par empty repository banayein. PDFs, `.env` aur virtual
environment upload na karein; ye `.gitignore` mein included hain.

## Abhi user ko kya provide karna hoga
- Apni PDFs (test karne ke liye).
- LLM-generated answers chahiye hon to apni API key (`LLM_API_KEY`).
  Baghair key ke extractive cited answers kaam karte hain.
