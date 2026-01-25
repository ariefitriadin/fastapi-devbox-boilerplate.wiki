# Adding RAG (Retrieval Augmented Generation)

Build an AI system that can answer questions from your own documents using RAG.

---

## 🎯 What You'll Build

A complete RAG system with:
- ✅ Document upload and processing
- ✅ Text chunking and embedding generation
- ✅ Vector storage with pgvector
- ✅ Semantic search
- ✅ Context-aware AI responses
- ✅ Source citations

**Total Time:** 60-90 minutes  
**Difficulty:** Advanced  
**Cost:** $0.00 with Ollama + local embeddings

---

## 📋 What is RAG?

**RAG = Retrieval Augmented Generation**

### The Problem
LLMs don't know about:
- Your private documents
- Recent information (after training cutoff)
- Company-specific knowledge
- Domain-specific data

### The Solution
RAG combines:
1. **Retrieval** - Find relevant documents from your database
2. **Augmentation** - Add context to the prompt
3. **Generation** - LLM generates answer using context

### How It Works

```
User Question: "What is our refund policy?"
        ↓
   Embed Question → [0.23, 0.45, 0.12, ...]
        ↓
   Search Vector DB → Find similar documents
        ↓
   Retrieve Context → "Refunds within 30 days..."
        ↓
   Build Prompt → Question + Context
        ↓
   LLM Generation → "According to your policy..."
        ↓
   Response + Citations
```

---

## 📝 Prerequisites

Before starting:
- ✅ Completed [[Installation Guide]]
- ✅ PostgreSQL with pgvector extension
- ✅ Basic understanding of embeddings
- ✅ Familiarity with [[Building a Chatbot]]

---

## 🔧 Step 1: Enable pgvector Extension

### Install pgvector Extension

```bash
# Enter devbox shell
devbox shell

# Connect to PostgreSQL
psql -p 5433 -d postgres

# Enable pgvector
CREATE EXTENSION IF NOT EXISTS vector;

# Verify
\dx

# You should see 'vector' in the list
# Exit psql
\q
```

### Create Migration

**File:** `migrations/versions/002_add_vector_extension.py`

```bash
# Generate migration
poetry run alembic revision -m "Add pgvector extension"
```

Edit the migration file:

```python
"""Add pgvector extension

Revision ID: 002
"""
from alembic import op

def upgrade():
    # Enable pgvector extension
    op.execute('CREATE EXTENSION IF NOT EXISTS vector')

def downgrade():
    op.execute('DROP EXTENSION IF EXISTS vector')
```

Apply migration:

```bash
poetry run alembic upgrade head
```

---

## 📝 Step 2: Create Database Models

**File:** `app/models/document.py`

```python
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, Float
from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector

from app.core.database import Base


class Document(Base):
    """Document for RAG system"""
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    content = Column(Text)
    source = Column(String, nullable=True)  # file path, URL, etc.
    metadata = Column(JSONB, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class DocumentChunk(Base):
    """Text chunks with embeddings"""
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, index=True)
    chunk_index = Column(Integer)  # Order in document
    content = Column(Text)
    
    # Vector embedding (384 dimensions for all-MiniLM-L6-v2)
    embedding = Column(Vector(384))
    
    # Metadata
    token_count = Column(Integer, default=0)
    metadata = Column(JSONB, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<Chunk {self.id}: {self.content[:50]}...>"
```

**Create migration:**

```bash
poetry run alembic revision --autogenerate -m "Add document and chunk models"
poetry run alembic upgrade head
```

---

## 📝 Step 3: Create Embedding Service

**File:** `app/services/ai/embeddings/__init__.py`

```python
"""Embedding services for RAG"""
```

**File:** `app/services/ai/embeddings/local_embeddings.py`

```python
"""
Local embeddings using sentence-transformers
FREE, runs locally, no API costs
"""
import logging
from typing import List
from sentence_transformers import SentenceTransformer

from app.core.ai_config import AISettings

logger = logging.getLogger(__name__)


class LocalEmbeddingProvider:
    """
    Local embedding generation using sentence-transformers
    
    Model: all-MiniLM-L6-v2
    - Dimensions: 384
    - Size: 80MB
    - Speed: Very fast
    - Quality: Good
    - Cost: FREE
    """
    
    def __init__(self, settings: AISettings):
        self.settings = settings
        self.model_name = settings.local_embedding_model
        self._model = None
        
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model"""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded")
        return self._model
    
    @property
    def dimension(self) -> int:
        """Embedding dimension"""
        return self.settings.embedding_dimension
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text
        
        Args:
            text: Query text to embed
            
        Returns:
            List of floats (embedding vector)
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple documents (batch processing)
        
        Args:
            texts: List of document texts
            
        Returns:
            List of embedding vectors
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return [emb.tolist() for emb in embeddings]
    
    def embed_documents_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Embed documents in batches (for large datasets)
        
        Args:
            texts: List of texts
            batch_size: Batch size for processing
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.embed_documents(batch)
            all_embeddings.extend(embeddings)
            
            if (i + batch_size) % 100 == 0:
                logger.info(f"Embedded {i + batch_size}/{len(texts)} documents")
        
        return all_embeddings
```

---

## 📝 Step 4: Create Document Processing Service

**File:** `app/services/document_processor.py`

```python
"""
Document processing and chunking service
"""
import re
from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.document import Document, DocumentChunk
from app.services.ai.embeddings.local_embeddings import LocalEmbeddingProvider
from app.core.ai_config import ai_settings


class DocumentProcessor:
    """Process documents for RAG"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.embedding_provider = LocalEmbeddingProvider(ai_settings)
    
    def chunk_text(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[str]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Text to chunk
            chunk_size: Target chunk size (in characters)
            overlap: Overlap between chunks
            
        Returns:
            List of text chunks
        """
        # Clean text
        text = re.sub(r'\s+', ' ', text).strip()
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap
        
        return chunks
    
    async def process_document(
        self,
        title: str,
        content: str,
        source: Optional[str] = None,
        metadata: Optional[dict] = None,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> Document:
        """
        Process a document: store, chunk, and embed
        
        Args:
            title: Document title
            content: Document content
            source: Source (file path, URL, etc.)
            metadata: Additional metadata
            chunk_size: Chunk size in characters
            overlap: Overlap between chunks
            
        Returns:
            Created Document object
        """
        # Create document
        document = Document(
            title=title,
            content=content,
            source=source,
            metadata=metadata or {}
        )
        
        self.db.add(document)
        await self.db.flush()
        
        # Chunk the text
        chunks = self.chunk_text(content, chunk_size, overlap)
        
        # Generate embeddings (batch for efficiency)
        embeddings = self.embedding_provider.embed_documents(chunks)
        
        # Store chunks with embeddings
        for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            chunk = DocumentChunk(
                document_id=document.id,
                chunk_index=idx,
                content=chunk_text,
                embedding=embedding,
                token_count=len(chunk_text.split()),
                metadata={
                    "chunk_size": len(chunk_text),
                    "position": idx
                }
            )
            self.db.add(chunk)
        
        await self.db.commit()
        await self.db.refresh(document)
        
        return document
    
    async def get_document(self, document_id: int) -> Optional[Document]:
        """Get document by ID"""
        result = await self.db.execute(
            select(Document).where(Document.id == document_id)
        )
        return result.scalar_one_or_none()
    
    async def list_documents(self, limit: int = 50) -> List[Document]:
        """List all documents"""
        result = await self.db.execute(
            select(Document).order_by(Document.created_at.desc()).limit(limit)
        )
        return result.scalars().all()
    
    async def delete_document(self, document_id: int) -> bool:
        """Delete document and its chunks"""
        document = await self.get_document(document_id)
        if not document:
            return False
        
        # Delete chunks
        await self.db.execute(
            f"DELETE FROM document_chunks WHERE document_id = {document_id}"
        )
        
        # Delete document
        await self.db.delete(document)
        await self.db.commit()
        
        return True
```

---

## 📝 Step 5: Create Vector Search Service

**File:** `app/services/vector_search.py`

```python
"""
Vector similarity search service
"""
from typing import List, Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

from app.models.document import DocumentChunk, Document
from app.services.ai.embeddings.local_embeddings import LocalEmbeddingProvider
from app.core.ai_config import ai_settings


class VectorSearchService:
    """Semantic search using vector similarity"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.embedding_provider = LocalEmbeddingProvider(ai_settings)
    
    async def search(
        self,
        query: str,
        limit: int = 5,
        similarity_threshold: float = 0.7
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Search for similar document chunks
        
        Args:
            query: Search query
            limit: Maximum number of results
            similarity_threshold: Minimum similarity score (0-1)
            
        Returns:
            List of (chunk, similarity_score) tuples
        """
        # Generate query embedding
        query_embedding = self.embedding_provider.embed_query(query)
        
        # Perform vector similarity search using cosine similarity
        sql = text("""
            SELECT 
                dc.id,
                dc.document_id,
                dc.chunk_index,
                dc.content,
                dc.token_count,
                dc.metadata,
                dc.created_at,
                1 - (dc.embedding <=> :query_embedding) as similarity
            FROM document_chunks dc
            WHERE 1 - (dc.embedding <=> :query_embedding) > :threshold
            ORDER BY dc.embedding <=> :query_embedding
            LIMIT :limit
        """)
        
        result = await self.db.execute(
            sql,
            {
                "query_embedding": query_embedding,
                "threshold": similarity_threshold,
                "limit": limit
            }
        )
        
        rows = result.fetchall()
        
        # Convert to objects
        results = []
        for row in rows:
            chunk = DocumentChunk(
                id=row.id,
                document_id=row.document_id,
                chunk_index=row.chunk_index,
                content=row.content,
                token_count=row.token_count,
                metadata=row.metadata,
                created_at=row.created_at
            )
            similarity = float(row.similarity)
            results.append((chunk, similarity))
        
        return results
    
    async def get_document_context(
        self,
        query: str,
        limit: int = 3
    ) -> Tuple[str, List[dict]]:
        """
        Get formatted context and sources for RAG
        
        Args:
            query: User query
            limit: Number of chunks to retrieve
            
        Returns:
            (formatted_context, sources)
        """
        # Search for relevant chunks
        results = await self.search(query, limit=limit)
        
        if not results:
            return "", []
        
        # Build context string
        context_parts = []
        sources = []
        
        for idx, (chunk, similarity) in enumerate(results, 1):
            # Get document info
            doc_result = await self.db.execute(
                text("SELECT id, title, source FROM documents WHERE id = :doc_id"),
                {"doc_id": chunk.document_id}
            )
            doc_row = doc_result.fetchone()
            
            # Add to context
            context_parts.append(
                f"[Source {idx}] {chunk.content}"
            )
            
            # Track source
            sources.append({
                "document_id": chunk.document_id,
                "document_title": doc_row.title if doc_row else "Unknown",
                "chunk_id": chunk.id,
                "similarity": similarity,
                "content": chunk.content[:200] + "..."
            })
        
        context = "\n\n".join(context_parts)
        
        return context, sources
```

---

## 📝 Step 6: Create RAG Service

**File:** `app/services/rag_service.py`

```python
"""
RAG (Retrieval Augmented Generation) Service
"""
from typing import Optional, Tuple, List
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.ai import get_ai_factory
from app.services.vector_search import VectorSearchService
from app.core.ai_config import LLMProvider


class RAGService:
    """RAG query service"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.vector_search = VectorSearchService(db)
        self.ai_factory = get_ai_factory()
    
    async def query(
        self,
        question: str,
        provider: Optional[LLMProvider] = None,
        num_sources: int = 3,
        temperature: float = 0.3,
        max_tokens: int = 500
    ) -> Tuple[str, List[dict], dict]:
        """
        Answer a question using RAG
        
        Args:
            question: User's question
            provider: LLM provider to use
            num_sources: Number of source chunks to retrieve
            temperature: LLM temperature
            max_tokens: Max tokens in response
            
        Returns:
            (answer, sources, usage_metrics)
        """
        # Retrieve relevant context
        context, sources = await self.vector_search.get_document_context(
            question,
            limit=num_sources
        )
        
        if not context:
            return (
                "I don't have enough information to answer that question.",
                [],
                {"total_tokens": 0, "cost_usd": 0.0}
            )
        
        # Build RAG prompt
        prompt = self._build_rag_prompt(question, context)
        
        # Generate answer
        llm = self.ai_factory.create_llm_client(provider=provider)
        response = await llm.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Return answer with sources
        return (
            response.content,
            sources,
            {
                "total_tokens": response.usage.total_tokens,
                "cost_usd": response.usage.cost_usd,
                "latency_ms": response.usage.latency_ms,
                "model": response.usage.model,
                "provider": response.usage.provider
            }
        )
    
    def _build_rag_prompt(self, question: str, context: str) -> str:
        """Build prompt for RAG"""
        return f"""You are a helpful assistant that answers questions based on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer the question using ONLY the information from the context above
- If the context doesn't contain enough information, say so
- Be concise and accurate
- Cite sources using [Source N] format when referencing specific information

Answer:"""
```

---

## 📝 Step 7: Create API Endpoints

**File:** `app/api/v1/endpoints/rag.py`

```python
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel, Field

from app.core.database import get_db
from app.services.document_processor import DocumentProcessor
from app.services.rag_service import RAGService
from app.core.ai_config import LLMProvider


router = APIRouter(prefix="/rag", tags=["RAG"])


# Schemas
class DocumentUploadResponse(BaseModel):
    document_id: int
    title: str
    chunks_created: int
    message: str


class RAGQueryRequest(BaseModel):
    question: str = Field(..., description="Question to ask")
    provider: Optional[str] = Field(None, description="LLM provider")
    num_sources: int = Field(3, ge=1, le=10, description="Number of sources")
    temperature: float = Field(0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(500, gt=0, le=2000)


class SourceInfo(BaseModel):
    document_id: int
    document_title: str
    chunk_id: int
    similarity: float
    content: str


class RAGQueryResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    usage: dict


class DocumentInfo(BaseModel):
    id: int
    title: str
    source: Optional[str]
    content_preview: str
    created_at: str


# Endpoints
@router.post("/upload/text", response_model=DocumentUploadResponse)
async def upload_text_document(
    title: str = Form(...),
    content: str = Form(...),
    source: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload a text document for RAG
    
    Example:
    ```bash
    curl -X POST "http://localhost:8000/api/v1/rag/upload/text" \
      -F "title=Company Policy" \
      -F "content=Our refund policy..." \
      -F "source=policy.txt"
    ```
    """
    processor = DocumentProcessor(db)
    
    try:
        document = await processor.process_document(
            title=title,
            content=content,
            source=source
        )
        
        # Count chunks
        from sqlalchemy import select, func
        from app.models.document import DocumentChunk
        chunk_count = await db.execute(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document.id
            )
        )
        
        return DocumentUploadResponse(
            document_id=document.id,
            title=document.title,
            chunks_created=chunk_count.scalar(),
            message="Document processed successfully"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@router.post("/upload/file", response_model=DocumentUploadResponse)
async def upload_file_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload a file document for RAG
    
    Supported: .txt, .md
    """
    # Check file type
    allowed_extensions = ['.txt', '.md']
    file_ext = '.' + file.filename.split('.')[-1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {allowed_extensions}"
        )
    
    # Read content
    content = await file.read()
    content_str = content.decode('utf-8')
    
    # Use filename as title if not provided
    doc_title = title or file.filename
    
    processor = DocumentProcessor(db)
    
    try:
        document = await processor.process_document(
            title=doc_title,
            content=content_str,
            source=file.filename
        )
        
        # Count chunks
        from sqlalchemy import select, func
        from app.models.document import DocumentChunk
        chunk_count = await db.execute(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document.id
            )
        )
        
        return DocumentUploadResponse(
            document_id=document.id,
            title=document.title,
            chunks_created=chunk_count.scalar(),
            message=f"File '{file.filename}' processed successfully"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@router.post("/query", response_model=RAGQueryResponse)
async def query_rag(
    request: RAGQueryRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Ask a question using RAG
    
    Example:
    ```json
    {
        "question": "What is the refund policy?",
        "num_sources": 3,
        "temperature": 0.3
    }
    ```
    """
    rag_service = RAGService(db)
    
    # Parse provider
    provider = None
    if request.provider:
        try:
            provider = LLMProvider(request.provider)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid provider: {request.provider}")
    
    try:
        answer, sources, usage = await rag_service.query(
            question=request.question,
            provider=provider,
            num_sources=request.num_sources,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        return RAGQueryResponse(
            answer=answer,
            sources=[SourceInfo(**source) for source in sources],
            usage=usage
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")


@router.get("/documents", response_model=List[DocumentInfo])
async def list_documents(
    limit: int = 50,
    db: AsyncSession = Depends(get_db)
):
    """List all documents"""
    processor = DocumentProcessor(db)
    documents = await processor.list_documents(limit=limit)
    
    return [
        DocumentInfo(
            id=doc.id,
            title=doc.title,
            source=doc.source,
            content_preview=doc.content[:200] + "...",
            created_at=doc.created_at.isoformat()
        )
        for doc in documents
    ]


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: int,
    db: AsyncSession = Depends(get_db)
):
    """Delete a document and its chunks"""
    processor = DocumentProcessor(db)
    
    deleted = await processor.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return {"message": f"Document {document_id} deleted"}
```

**Register router in `app/main.py`:**

```python
from app.api.v1.endpoints import rag

app.include_router(rag.router, prefix="/api/v1")
```

---

## 🧪 Step 8: Test Your RAG System

### 1. Install Dependencies

```bash
poetry add sentence-transformers pgvector
```

### 2. Upload a Document

```bash
curl -X POST "http://localhost:8000/api/v1/rag/upload/text" \
  -F "title=Company Refund Policy" \
  -F "content=Our company offers a 30-day money-back guarantee. Customers can request a full refund within 30 days of purchase. Refunds are processed within 5-7 business days. To request a refund, contact support@company.com with your order number." \
  -F "source=policy.txt"
```

**Response:**
```json
{
  "document_id": 1,
  "title": "Company Refund Policy",
  "chunks_created": 2,
  "message": "Document processed successfully"
}
```

### 3. Ask Questions

```bash
curl -X POST "http://localhost:8000/api/v1/rag/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the refund policy?",
    "num_sources": 3,
    "temperature": 0.3
  }'
```

**Response:**
```json
{
  "answer": "According to [Source 1], our company offers a 30-day money-back guarantee. Customers can request a full refund within 30 days of purchase. Refunds are processed within 5-7 business days.",
  "sources": [
    {
      "document_id": 1,
      "document_title": "Company Refund Policy",
      "chunk_id": 1,
      "similarity": 0.89,
      "content": "Our company offers a 30-day money-back guarantee..."
    }
  ],
  "usage": {
    "total_tokens": 123,
    "cost_usd": 0.0,
    "latency_ms": 1234,
    "model": "llama3.1:8b",
    "provider": "ollama"
  }
}
```

### 4. Upload Multiple Documents

```bash
# Product info
curl -X POST "http://localhost:8000/api/v1/rag/upload/text" \
  -F "title=Product Specifications" \
  -F "content=Our premium widget weighs 2.5kg and measures 30cm x 20cm x 10cm. It features Bluetooth 5.0, USB-C charging, and a 10-hour battery life."

# FAQ
curl -X POST "http://localhost:8000/api/v1/rag/upload/text" \
  -F "title=Frequently Asked Questions" \
  -F "content=Q: Is the widget waterproof? A: Yes, it has IP67 rating. Q: What warranty do you offer? A: 2-year limited warranty."
```

### 5. Test Complex Queries

```bash
# Question spanning multiple documents
curl -X POST "http://localhost:8000/api/v1/rag/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Is the product waterproof and what is the warranty?",
    "num_sources": 5
  }'
```

---

## 📊 Step 9: Test with Python

**File:** `test_rag.py`

```python
import asyncio
import requests

BASE_URL = "http://localhost:8000/api/v1/rag"

def upload_document(title: str, content: str):
    """Upload a document"""
    response = requests.post(
        f"{BASE_URL}/upload/text",
        data={
            "title": title,
            "content": content,
            "source": f"{title.lower().replace(' ', '_')}.txt"
        }
    )
    return response.json()

def query_rag(question: str, num_sources: int = 3):
    """Ask a question"""
    response = requests.post(
        f"{BASE_URL}/query",
        json={
            "question": question,
            "num_sources": num_sources,
            "temperature": 0.3
        }
    )
    return response.json()

def main():
    # Upload documents
    print("📄 Uploading documents...")
    
    docs = [
        ("Python Guide", "Python is a high-level programming language. It's known for its simple syntax and readability. Python is widely used in web development, data science, and AI."),
        ("FastAPI Tutorial", "FastAPI is a modern web framework for Python. It's fast, easy to use, and has automatic API documentation. FastAPI uses Python type hints for validation."),
        ("Database Guide", "PostgreSQL is a powerful relational database. It supports advanced features like JSON storage and full-text search. pgvector extension adds vector similarity search.")
    ]
    
    for title, content in docs:
        result = upload_document(title, content)
        print(f"✅ Uploaded: {title} ({result['chunks_created']} chunks)")
    
    print("\n" + "="*60 + "\n")
    
    # Ask questions
    questions = [
        "What is Python?",
        "How does FastAPI work?",
        "What database features are mentioned?",
        "Tell me about web frameworks"
    ]
    
    for question in questions:
        print(f"❓ Question: {question}")
        result = query_rag(question)
        print(f"💡 Answer: {result['answer']}\n")
        print(f"📚 Sources: {len(result['sources'])} documents")
        print(f"💰 Cost: ${result['usage']['cost_usd']:.4f}")
        print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    main()
```

**Run it:**
```bash
poetry run python test_rag.py
```

---

## 🎯 Step 10: Advanced Features

### Hybrid Search (Keyword + Semantic)

```python
# In vector_search.py, add:
async def hybrid_search(
    self,
    query: str,
    limit: int = 5
) -> List[Tuple[DocumentChunk, float]]:
    """
    Hybrid search: combine keyword and semantic search
    """
    # Semantic search
    semantic_results = await self.search(query, limit=limit*2)
    
    # Keyword search (using PostgreSQL full-text search)
    keyword_sql = text("""
        SELECT 
            dc.id,
            dc.document_id,
            dc.chunk_index,
            dc.content,
            dc.token_count,
            dc.metadata,
            dc.created_at,
            ts_rank(to_tsvector('english', dc.content), plainto_tsquery('english', :query)) as rank
        FROM document_chunks dc
        WHERE to_tsvector('english', dc.content) @@ plainto_tsquery('english', :query)
        ORDER BY rank DESC
        LIMIT :limit
    """)
    
    keyword_result = await self.db.execute(keyword_sql, {"query": query, "limit": limit*2})
    keyword_rows = keyword_result.fetchall()
    
    # Combine and deduplicate
    combined = {}
    
    for chunk, score in semantic_results:
        combined[chunk.id] = (chunk, score * 0.7)  # Weight semantic 70%
    
    for row in keyword_rows:
        if row.id in combined:
            # Boost score for items in both
            chunk, existing_score = combined[row.id]
            combined[row.id] = (chunk, existing_score + float(row.rank) * 0.3)
        else:
            chunk = DocumentChunk(
                id=row.id,
                document_id=row.document_id,
                chunk_index=row.chunk_index,
                content=row.content,
                token_count=row.token_count,
                metadata=row.metadata,
                created_at=row.created_at
            )
            combined[row.id] = (chunk, float(row.rank) * 0.3)  # Weight keyword 30%
    
    # Sort by combined score
    sorted_results = sorted(combined.values(), key=lambda x: x[1], reverse=True)
    
    return sorted_results[:limit]
```

### Re-ranking

```python
# Add to rag_service.py:
async def query_with_rerank(
    self,
    question: str,
    initial_k: int = 10,
    final_k: int = 3,
    **kwargs
) -> Tuple[str, List[dict], dict]:
    """
    Query with re-ranking for better relevance
    
    1. Retrieve more candidates (initial_k)
    2. Re-rank using cross-encoder
    3. Use top final_k for generation
    """
    # Get more initial candidates
    results = await self.vector_search.search(question, limit=initial_k)
    
    if not results:
        return "I don't have enough information.", [], {}
    
    # Re-rank using similarity to question
    # (In production, use a cross-encoder model)
    reranked = sorted(results, key=lambda x: x[1], reverse=True)[:final_k]
    
    # Build context from top results
    context_parts = []
    sources = []
    
    for idx, (chunk, similarity) in enumerate(reranked, 1):
        context_parts.append(f"[Source {idx}] {chunk.content}")
        sources.append({
            "chunk_id": chunk.id,
            "similarity": similarity,
            "content": chunk.content[:200] + "..."
        })
    
    context = "\n\n".join(context_parts)
    prompt = self._build_rag_prompt(question, context)
    
    # Generate answer
    llm = self.ai_factory.create_llm_client()
    response = await llm.generate(prompt, temperature=0.3)
    
    return response.content, sources, {
        "total_tokens": response.usage.total_tokens,
        "cost_usd": response.usage.cost_usd
    }
```

---

## 📚 Step 11: Best Practices

### 1. Chunk Size Optimization

```python
# Test different chunk sizes
chunk_sizes = [200, 500, 1000]
overlaps = [20, 50, 100]

for size in chunk_sizes:
    for overlap in overlaps:
        document = await processor.process_document(
            title=f"Test_{size}_{overlap}",
            content=content,
            chunk_size=size,
            overlap=overlap
        )
        # Test retrieval quality
```

### 2. Embedding Model Selection

```python
# In ai_config.py, try different models:
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dim, fast
# LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"  # 768 dim, better quality
# LOCAL_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # Multilingual
```

### 3. Index Optimization

```sql
-- Add index for faster vector search
CREATE INDEX ON document_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Add full-text search index
CREATE INDEX ON document_chunks USING gin(to_tsvector('english', content));
```

### 4. Caching

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def get_cached_embedding(text: str):
    """Cache embeddings for common queries"""
    return embedding_provider.embed_query(text)
```

---

## 🐛 Troubleshooting

### "pgvector extension not found"

```bash
# Install pgvector
psql -p 5433 -d postgres -c "CREATE EXTENSION vector;"

# Verify
psql -p 5433 -d postgres -c "\dx"
```

### "Model download slow"

```python
# Pre-download the model
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
# Model cached in ~/.cache/torch/sentence_transformers/
```

### "Out of memory with large documents"

```python
# Process in batches
async def process_large_document(content: str):
    chunks = processor.chunk_text(content)
    
    # Process in batches of 50
    for i in range(0, len(chunks), 50):
        batch = chunks[i:i+50]
        embeddings = embedding_provider.embed_documents(batch)
        # Store batch
```

### "Slow search queries"

```sql
-- Create index for better performance
CREATE INDEX idx_embedding ON document_chunks USING ivfflat (embedding vector_cosine_ops);

-- Update table statistics
ANALYZE document_chunks;
```

---

## 💰 Cost Comparison

### Option 1: Ollama + Local Embeddings (FREE)
```
Embeddings: FREE (sentence-transformers)
LLM: FREE (Ollama)
Storage: PostgreSQL (local)

Monthly cost: $0.00
```

### Option 2: OpenAI Everything
```
Embeddings: $0.13 per 1M tokens (text-embedding-3-small)
LLM: $0.15-$5.00 per 1M tokens
Storage: PostgreSQL (cloud)

Example: 10K documents, 1K queries/month
- Embedding cost: ~$2
- LLM cost: ~$5
- Storage: ~$10
Monthly cost: ~$17
```

### Option 3: Hybrid (Recommended)
```
Embeddings: FREE (local)
LLM: OpenAI gpt-4o-mini
Storage: PostgreSQL (local or cloud)

Monthly cost: ~$5-10
```

---

## 🎯 Summary

You've built a complete RAG system with:
- ✅ Document upload and processing
- ✅ Text chunking with overlap
- ✅ Local embeddings (FREE)
- ✅ Vector storage in PostgreSQL
- ✅ Semantic search
- ✅ Context-aware AI responses
- ✅ Source citations
- ✅ REST API endpoints

**Total Cost: $0.00** with Ollama + local embeddings! 🎉

---

## 🚀 Next Steps

1. **Add PDF Support** - Use PyPDF2 or pdfplumber
2. **Web Scraping** - Add URL document ingestion
3. **Advanced Chunking** - Use LangChain's text splitters
4. **Multi-modal RAG** - Add image search
5. **Conversation Memory** - Combine with [[Building a Chatbot]]
6. **Production Deploy** - See [[Docker Production Setup]]

---

## 📖 Related Guides

- [[Building a Chatbot]] - Combine RAG with chat
- [[Ollama Complete Guide]] - Optimize LLM performance
- [[Provider Comparison]] - Choose the best LLM
- [[Quick Start Tutorial]] - RAG basics

---

**Congratulations!** You now have a production-ready RAG system! 🚀