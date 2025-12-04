import streamlit as st
import tempfile
from PyPDF2 import PdfReader
from dotenv import load_dotenv
import os
import sys
import logging

# --- Import OCR & Image Cleaning libraries ---
from pdf2image import convert_from_bytes
import pytesseract
from PIL import Image
import cv2 
import numpy as np 
# ---------------------------------

# --- Import LangChain libraries ---
from langchain_community.llms import Ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# ---------------------------------
# ---------------------------------

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format='%(asctime)s - %(levelname)s - %(message)s')

# Load environment variables
load_dotenv()

# --- CONFIGURATION: Tesseract Path ---
try:
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
except Exception as e:
    logging.warning(f"Tesseract path error: {e}")

# --------------------------------------------------------------------

def load_model():
    try:
        model = Ollama(model="mistral")
        return model
    except Exception as e:
        st.error("Connection Error: Is Ollama running? Run 'ollama run mistral' in a terminal.")
        raise e


# 2. Image Preprocessing
def preprocess_image_for_ocr(image):
    try:
        open_cv_image = np.array(image)
        gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        return thresh
    except Exception as e:
        return np.array(image) 

# 3. OCR Extraction
def extract_text_with_ocr(pdf_bytes):
    try:
        images = convert_from_bytes(pdf_bytes)
        page_texts = [] 
        for i, img in enumerate(images):
            logging.info(f"Scanning page {i+1}...")
            processed_img = preprocess_image_for_ocr(img)
            text = pytesseract.image_to_string(processed_img) 
            page_texts.append(text) 
        return page_texts 
    except Exception as e:
        logging.error(f"OCR Failed: {e}")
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
            os.remove(tmp_path) 
        except:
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

# 5. Chunking
def split_into_chunks(text, chunk_size=1000, overlap=200):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks

# 6. Vector Store Builder
def build_vector_store(uploaded_files):
    try:
        all_page_data = extract_text_from_pdfs(uploaded_files)
        if not all_page_data: return None

        splitter = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", cache_folder="models")
        texts, metadatas = [], []
        
        for page_data in all_page_data:
            if not page_data["text"].strip(): continue
            chunks = split_into_chunks(page_data["text"])
            for chunk in chunks:
                texts.append(chunk)
                metadatas.append({"source": page_data["source"], "page": page_data["page"]}) 

        if not texts: return None

        vector_store = FAISS.from_texts(texts, splitter, metadatas=metadatas)
        return vector_store
    except Exception as e:
        logging.error(f"Build failed: {e}")
        return None

# 7. Answer Query
def answer_query(query, vector_store, model):
    try:
        docs = vector_store.similarity_search(query, k=3) 
        
        context_parts = []
        sources = []
        
        for d in docs:
            src = d.metadata['source']
            pg = d.metadata.get('page', 'N/A')
            context_parts.append(f"From {src} (Page {pg}):\n{d.page_content}")
            
            citation = f"{src} (Page {pg})"
            if citation not in sources: sources.append(citation)
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""<s>[INST] You are a helpful assistant. Answer based ONLY on the context below.
If the answer is not in the context, say "I cannot find the answer in the documents."

Context:
{context}

Question: {query} [/INST]"""
        
        response = model.invoke(prompt)
        
        if sources:
            response += "\n\n**Sources:**\n* " + "\n* ".join(sources)
        
        return response 
    except Exception as e:
        return f"Error generating answer: {e}"

# 8. UI Layout (UPDATED WITH TOGGLE EDIT BUTTON)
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
    # NEW: Track if we are in "Edit Mode"
    if "edit_mode" not in st.session_state:
        st.session_state.edit_mode = False

    # --- Sidebar: Upload ---
    with st.sidebar:
        uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        if uploaded_files and st.button("Process Documents"):
            with st.spinner("Scanning & Indexing... (This may take a moment for OCR)"):
                vs = build_vector_store(uploaded_files)
                if vs:
                    st.session_state.vector_store = vs
                    st.success("Index Created Successfully!")

    # --- Main Area: Query & Answer ---
    if st.session_state.vector_store:
        query = st.text_input("Ask a question about your documents:")

        if query:
            # Only run the AI if the user typed a NEW question
            if query != st.session_state.last_query:
                model = load_model()
                with st.spinner("Analyzing..."):
                    answer = answer_query(query, st.session_state.vector_store, model)
                    
                    # Update session state
                    st.session_state.last_answer = answer
                    st.session_state.last_query = query
                    st.session_state.edit_mode = False # Reset edit mode on new question
            
            # --- THE NEW TOGGLE UI ---
            st.markdown("### Answer")

            # LOGIC: If Edit Mode is True -> Show Text Area. Else -> Show Markdown.
            if st.session_state.edit_mode:
                # --- EDIT MODE ---
                edited_answer = st.text_area(
                    "Edit the answer below:", 
                    value=st.session_state.last_answer, 
                    height=300
                )
                col1, col2 = st.columns([1, 5])
                with col1:
                    if st.button("💾 Save Changes"):
                        st.session_state.last_answer = edited_answer
                        st.session_state.edit_mode = False # Switch back to read-only
                        st.rerun() # Force reload to show the change
            else:
                # --- READ-ONLY MODE ---
                st.write(st.session_state.last_answer)
                col1, col2 = st.columns([1, 5])
                with col1:
                    if st.button("✏️ Edit Answer"):
                        st.session_state.edit_mode = True # Switch to edit mode
                        st.rerun() # Force reload to show the text area

if __name__ == "__main__":
    main()
