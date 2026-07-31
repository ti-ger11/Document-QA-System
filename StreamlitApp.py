import streamlit as st
import tempfile
from PyPDF2 import PdfReader
from dotenv import load_dotenv
import os
import sys
import logging
import shutil
from pathlib import Path

# --- Import OCR & Image Cleaning libraries ---
from pdf2image import convert_from_bytes
import pytesseract
from PIL import Image
import cv2
import numpy as np
# ---------------------------------

# --- LangChain / Embedding / Vectorstore ---
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
# ---------------------------------

# Local LLM adapter (select provider via env var)
import llm_client

# ---------------------------------
# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format='%(asctime)s - %(levelname)s - %(message)s')

# Load environment variables
load_dotenv()

STORAGE_DIR = Path("storage")
FAISS_INDEX_DIR = STORAGE_DIR / "faiss_index"

# --- CONFIGURATION: Tesseract Path (portable) ---
tess_cmd = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
if tess_cmd:
    pytesseract.pytesseract.tesseract_cmd = tess_cmd
else:
    logging.warning("Tesseract not found in PATH and TESSERACT_CMD not set — OCR fallback will be disabled.")

# --------------------------------------------------------------------

def try_load_local_index(embeddings):
    """Attempt to load a previously saved FAISS index from disk."""
    try:
        if FAISS_INDEX_DIR.exists():
            logging.info("Found local FAISS index; loading from disk...")
            vs = FAISS.load_local(str(FAISS_INDEX_DIR), embeddings)
            logging.info("FAISS index loaded.")
            return vs
    except Exception:
        logging.exception("Failed to load local FAISS index; continuing without it.")
    return None

# 2. Image Preprocessing
def preprocess_image_for_ocr(image):
    try:
        open_cv_image = np.array(image)
        gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        return thresh
    except Exception:
        logging.exception("Image preprocessing failed; returning original image array.")
        return np.array(image)

# 3. OCR Extraction
def extract_text_with_ocr(pdf_bytes):
    try:
        images = convert_from_bytes(pdf_bytes)
        page_texts = []
        for i, img in enumerate(images):
            logging.info(f"Scanning page {i+1} with OCR...")
            processed_img = preprocess_image_for_ocr(img)
            text = pytesseract.image_to_string(processed_img)
            page_texts.append(text)
        return page_texts
    except Exception:
        logging.exception("OCR extraction failed.")
        return []

# 4. Main Text Extractor
def extract_text_from_pdfs(uploaded_files):
    all_page_data = []

    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        pdf_bytes = uploaded_file.read()
        logging.info(f"Processing file: {file_name}")

        # A. Try Fast Digital Extraction
        digital_pages_text = []
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(pdf_bytes)
                tmp_path = tmp.name
            pdf_reader = PdfReader(tmp_path)
            for page in pdf_reader.pages:
                digital_pages_text.append(page.extract_text() or "")
            try:
                os.remove(tmp_path)
            except Exception:
                logging.debug("Could not remove temporary PDF file.")
        except Exception:
            logging.exception("Digital text extraction failed for file %s", file_name)
            digital_pages_text = []

        # B. Check if Digital Failed (Scanned PDF)
        full_digital_text = "\n".join(digital_pages_text).strip()

        if not full_digital_text:
            logging.info("No digital text found. Switching to OCR mode...")
            ocr_pages_text = extract_text_with_ocr(pdf_bytes)
            for i, page_text in enumerate(ocr_pages_text):
                all_page_data.append({"source": file_name, "page": i + 1, "text": page_text})
        else:
            for i, page_text in enumerate(digital_pages_text):
                all_page_data.append({"source": file_name, "page": i + 1, "text": page_text})

    return all_page_data

# 5. Chunking fallback (kept for backward compatibility)
def split_into_chunks(text, chunk_size=1000, overlap=200):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks

# 6. Vector Store Builder
def build_vector_store(uploaded_files):
    try:
        all_page_data = extract_text_from_pdfs(uploaded_files)
        if not all_page_data:
            return None

        texts = []
        metadatas = []
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

        for page_data in all_page_data:
            if not page_data["text"].strip():
                continue
            # Use LangChain splitter for better boundaries
            chunks = splitter.split_text(page_data["text"])
            for chunk in chunks:
                texts.append(chunk)
                metadatas.append({"source": page_data["source"], "page": page_data["page"]})

        if not texts:
            return None

        # Create embeddings object
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", cache_folder="models")
        vector_store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)

        # Persist to disk for later reuse
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            vector_store.save_local(str(FAISS_INDEX_DIR))
            logging.info("Saved FAISS index to disk.")
        except Exception:
            logging.exception("Failed to save FAISS index to disk; continuing with in-memory index.")

        return vector_store
    except Exception:
        logging.exception("Vector store build failed.")
        return None

# 7. Answer Query
def answer_query(query, vector_store):
    try:
        docs = vector_store.similarity_search(query, k=3)

        context_parts = []
        sources = []

        for d in docs:
            src = d.metadata.get("source", "unknown")
            pg = d.metadata.get("page", "N/A")
            context_parts.append(f"From {src} (Page {pg}):\n{d.page_content}")

            citation = f"{src} (Page {pg})"
            if citation not in sources:
                sources.append(citation)

        context = "\n\n".join(context_parts)

        prompt = f"""You are a helpful assistant. Answer based ONLY on the context below.
If the answer is not in the context, say "I cannot find the answer in the documents."

Context:
{context}

Question: {query}
"""

        # Use the llm_client adapter
        response_text = llm_client.generate(prompt)
        if sources:
            response_text += "\n\n**Sources:**\n* " + "\n* ".join(sources)

        return response_text
    except Exception:
        logging.exception("Error generating answer")
        return "Error generating answer. See logs."

# 8. UI Layout
def main():
    st.set_page_config(page_title="AI Document Scanner & QA", layout="wide")
    st.title("📄 AI Document Assistant (OCR Enabled)")
    st.markdown("Upload documents (Text or Scans), ask questions, and **edit the answers** if needed.")

    # --- Session State Initialization ---
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "last_query" not in st.session_state:
        st.session_state.last_query = ""
    if "last_answer" not in st.session_state:
        st.session_state.last_answer = ""
    if "edit_mode" not in st.session_state:
        st.session_state.edit_mode = False

    # Try to load persisted index on startup if available
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", cache_folder="models")
        loaded_vs = try_load_local_index(embeddings)
        if loaded_vs:
            st.session_state.vector_store = loaded_vs
    except Exception:
        logging.exception("Failed checking for existing embeddings/index at startup.")

    # --- Sidebar: Upload ---
    with st.sidebar:
        uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        if uploaded_files and st.button("Process Documents"):
            with st.spinner("Scanning & Indexing... (This may take a moment for OCR)"):
                vs = build_vector_store(uploaded_files)
                if vs:
                    st.session_state.vector_store = vs
                    st.success("Index Created Successfully!")
                else:
                    st.error("No text found in uploaded documents or indexing failed.")

    # --- Main Area: Query & Answer ---
    if st.session_state.vector_store:
        query = st.text_input("Ask a question about your documents:")

        if query:
            # Only run the AI if the user typed a NEW question
            if query != st.session_state.last_query:
                with st.spinner("Analyzing..."):
                    answer = answer_query(query, st.session_state.vector_store)

                    # Update session state
                    st.session_state.last_answer = answer
                    st.session_state.last_query = query
                    st.session_state.edit_mode = False  # Reset edit mode on new question

            # --- Answer UI ---
            st.markdown("### Answer")

            if st.session_state.edit_mode:
                edited_answer = st.text_area(
                    "Edit the answer below:",
                    value=st.session_state.last_answer,
                    height=300
                )
                col1, col2 = st.columns([1, 5])
                with col1:
                    if st.button("💾 Save Changes"):
                        st.session_state.last_answer = edited_answer
                        st.session_state.edit_mode = False
                        st.rerun()
            else:
                st.write(st.session_state.last_answer)
                col1, col2 = st.columns([1, 5])
                with col1:
                    if st.button("✏️ Edit Answer"):
                        st.session_state.edit_mode = True
                        st.rerun()

if __name__ == "__main__":
    main()
