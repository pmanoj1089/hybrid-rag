import os
from sentence_transformers import SentenceTransformer
import chromadb
from PyPDF2 import PdfReader
from pdf2image import convert_from_path
import pytesseract
from typing import List, Dict

class TraditionalRAG:
    def __init__(self, pdf_path: str = None):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Use persistent storage
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.client.get_or_create_collection(
            name="pdf_documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Check if collection is empty, then process PDF
        if pdf_path and os.path.exists(pdf_path):
            if self.collection.count() == 0:
                print(f"Processing PDF for Traditional RAG: {pdf_path}")
                self.process_pdf(pdf_path)
            else:
                print(f"ChromaDB already contains {self.collection.count()} documents. Skipping processing.")
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, str]]:
        """Extract text and OCR images from PDF"""
        chunks = []
        
        # Extract text
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                chunks.append({
                    'content': text,
                    'page': page_num + 1,
                    'type': 'text'
                })
        
        # OCR images (optional - requires poppler)
        try:
            images = convert_from_path(pdf_path)
            for page_num, image in enumerate(images):
                ocr_text = pytesseract.image_to_string(image)
                if ocr_text.strip():
                    chunks.append({
                        'content': ocr_text,
                        'page': page_num + 1,
                        'type': 'image_ocr'
                    })
        except Exception as e:
            # OCR is optional, continue without it
            pass
        
        return chunks
    
    def process_pdf(self, pdf_path: str):
        """Process PDF and store in ChromaDB"""
        chunks = self.extract_text_from_pdf(pdf_path)
        print(f"Extracted {len(chunks)} chunks from PDF")
        
        for idx, chunk in enumerate(chunks):
            embedding = self.model.encode(chunk['content']).tolist()
            self.collection.add(
                embeddings=[embedding],
                documents=[chunk['content']],
                metadatas=[{'page': chunk['page'], 'type': chunk['type']}],
                ids=[f"doc_{idx}"]
            )
        
        print(f"Successfully stored {len(chunks)} documents in ChromaDB")
    
    def query(self, query_text: str, n_results: int = 3) -> List[Dict]:
        """Query the vector database"""
        query_embedding = self.model.encode(query_text).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        retrieved_docs = []
        if results['documents']:
            for doc, metadata in zip(results['documents'][0], results['metadatas'][0]):
                retrieved_docs.append({
                    'content': doc,
                    'metadata': metadata
                })
        
        return retrieved_docs
