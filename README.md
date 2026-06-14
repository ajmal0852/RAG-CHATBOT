# RAG Chatbot with Google Gemini & Local Embeddings

A high-performance document-grounded RAG (Retrieval-Augmented Generation) chatbot built using Streamlit, FAISS-CPU, HuggingFace embeddings (`all-MiniLM-L6-v2`), and the official Google GenAI SDK (`google-genai`).

---

## Features

- **Document Grounding**: Strict prompt engineering ensures the chatbot only answers using your uploaded files. It states `"I cannot find the answer in the uploaded documents."` if the facts are missing.
- **RAG Debugging Console**: Displays retrieved chunks, character sizes, L2 similarity scores, final prompts, and message payloads in real-time.
- **Retrieval Verification Mode**: Perform document uploads and query searches to test retrieval accuracy without making LLM API calls.
- **Flexible File Formats**: Supports PDF, TXT, and DOCX files.
- **Safeguards**: Strict size (10MB), PDF page (15 pages), and character length (45,000 chars) limits to protect application resources.
- **Streamlit Caching**: Uses `@st.cache_resource` to speed up embedding and Gemini client loads.

---

## Local Setup

### 1. Prerequisites
Make sure you have Python 3.9+ installed.

### 2. Install Dependencies
Clone the repository and install requirements:
```bash
pip install -r requirements.txt
```

### 3. API Key Setup
Create a `.env` file in the root directory and add your Google Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
*(Get a free API key at [Google AI Studio](https://aistudio.google.com/))*

### 4. Running the Chatbot
Launch the Streamlit server:
```bash
streamlit run rag_chatbot.py
```

---

## Streamlit Cloud Deployment

This application is ready to deploy on **Streamlit Cloud** in a few clicks.

### 1. Push to GitHub
Make sure your repository has `requirements.txt` and `rag_chatbot.py` in the root. 
*(Do **not** commit your `.env` file containing secrets).*

### 2. Configure Streamlit Secrets
In your Streamlit Cloud dashboard:
1. Go to your App settings.
2. Select **Secrets**.
3. Add your Gemini API key in TOML format:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key_here"
   ```
4. Save the secrets. The application will automatically detect and authenticate using `st.secrets`.
