# Document-QA-System

OCR → chunking → embedding → transformer QA pipeline for multi-page PDF question answering.

This repository provides a Streamlit-based demo that extracts text from PDFs (digital-text first, OCR fallback), splits text into chunks, embeds them with sentence-transformers (all-MiniLM-L6-v2), stores embeddings in an in-memory FAISS vector store, and answers questions using a configurable LLM backend (OpenAI by default; Ollama optional).

What's in this PR
- Fixed requirements to match actual imports.
- Added portable Tesseract detection (TESSERACT_CMD env or system PATH).
- Added llm_client adapter to choose LLM via LLM_PROVIDER env var (openai or ollama).
- Replaced naive chunker with LangChain's RecursiveCharacterTextSplitter.
- Persist FAISS index to storage/faiss_index and attempt to load it on startup.
- Added .gitignore to ignore storage artifacts and common junk.
- Updated StreamlitApp.py to improve error handling and logging.

Quickstart (local)
1. Clone the repo and checkout the branch for this PR:

   git clone https://github.com/ti-ger11/Document-QA-System.git
   cd Document-QA-System
   git checkout fix/productionize-rag

2. Create a virtualenv and install dependencies:

   python -m venv .venv
   source .venv/bin/activate  # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt

3. Install Tesseract (required for OCR):
   - Ubuntu: sudo apt install tesseract-ocr
   - Mac (brew): brew install tesseract
   - Windows: install Tesseract and set TESSERACT_CMD env variable to the exe path

4. Set environment variables (create a .env file or export in your shell):

   # For OpenAI (default):
   OPENAI_API_KEY=your_openai_key
   OPENAI_MODEL=gpt-3.5-turbo

   # Optional: to use Ollama locally instead:
   # LLM_PROVIDER=ollama
   # OLLAMA_URL=http://localhost:11434/api/generate
   # OLLAMA_MODEL=mistral

5. Run the Streamlit app:

   streamlit run StreamlitApp.py

Notes
- FAISS index is saved to storage/faiss_index on successful build. storage/ is added to .gitignore — indices are not tracked in git.
- If you prefer indices tracked elsewhere (S3, volume, or a DB), update the save/load logic in StreamlitApp.py accordingly.

Next steps (recommended)
- Add hybrid retrieval (BM25 + dense) + RRF fusion and cross-encoder reranker.
- Add FastAPI wrapper so Streamlit becomes UI only and the service can be deployed behind an API.
- Add tests and a golden eval dataset for regression testing.

