# Hybrid RAG Pipeline

A hybrid retrieval-augmented generation system combining traditional vector search, knowledge graphs, and web search.

## Setup

1. Ensure `apache-kafka-beginner-guide.pdf` is in the project directory

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure `.env` file with your credentials:
   - OPENAI_API_KEY
   - NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
   - TAVILY_API_KEY

4. Install system dependencies (for OCR):
   - Tesseract OCR: `brew install tesseract` (macOS)
   - Poppler: `brew install poppler` (macOS)

## Run

```bash
streamlit run app.py
```

Click "Initialize System" in the sidebar to process the PDF file.

## Architecture

- `traditional_rag.py`: Vector search using ChromaDB and all-MiniLM-L6-v2
- `knowledge_graph.py`: Graph-based retrieval using Neo4j AuraDB
- `app.py`: Streamlit UI integrating both systems with GPT-4o-mini
