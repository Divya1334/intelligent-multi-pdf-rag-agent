# Intelligent Multi-PDF RAG AI Agent

## Project Overview
The Intelligent Multi-PDF RAG AI Agent is an AI-powered application that allows users to upload multiple PDF documents and ask questions about their content through a conversational interface.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate context-based answers using Google Gemini.

## Features
- Upload multiple PDF documents.
- Extract text from PDF files.
- Split documents into smaller text chunks.
- Generate embeddings using HuggingFace.
- Store and retrieve document embeddings using FAISS.
- Ask questions about uploaded PDFs.
- Generate answers using Google Gemini.
- Maintain conversational chat history.
- Display source PDF names and page numbers.

## Technologies Used
- Python
- Streamlit
- LangChain
- Google Gemini API
- HuggingFace Embeddings
- FAISS Vector Database
- PyPDF
- Python-dotenv

## Project Architecture

1. PDF Upload
2. Text Extraction
3. Text Chunking
4. Embedding Generation
5. Vector Storage using FAISS
6. Similarity Search
7. Context Retrieval
8. Answer Generation using Gemini

## Project Structure

```text
PDF_RAG_Agent/
│
├── app.py
├── rag_pipeline.py
├── config.py
├── requirements.txt
├── .env
├── .gitignore
├── README.md
│
├── data/
├── vectorstore/
└── venv/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PDF_RAG_Agent
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

Windows:

```bash
.\venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API Key

Create a `.env` file in the project folder:

```env
GOOGLE_API_KEY=your_google_api_key
```

### 6. Run the Application

```bash
streamlit run app.py
```

## How to Use

1. Open the application in your browser.
2. Upload one or multiple PDF documents.
3. Click the Process PDFs button.
4. Wait for document processing to finish.
5. Ask questions in the chat interface.
6. View AI-generated answers and their PDF source references.

## Future Enhancements
- Persistent vector database storage.
- Improved conversational question retrieval.
- Support for scanned PDFs using OCR.
- Document comparison and summarization.
- Advanced Agentic RAG capabilities.

## Author
CSE Data Science Graduate | Aspiring AI Engineer

