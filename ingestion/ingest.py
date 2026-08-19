"""
ingestion/ingest.py — Document ingestion pipeline for KnowHub.

This is the foundation of the entire RAG + RBAC system.
The key insight: RBAC in RAG isn't just about who can log in —
it's about tagging documents with role metadata AT INGESTION TIME,
so at query time we can filter by role before retrieval.

Most RAG tutorials skip this entirely. KnowHub does it properly.

Flow:
    docs/ folder → read files → chunk → embed → store in Qdrant
    with role metadata attached to every chunk.

Run:
    python ingest.py
"""

import os
import sys
import uuid
import hashlib
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# ── Config ──────────────────────────────────────────────────────────────────

QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION_NAME = "knowhub_docs"

# Role hierarchy — executive can see everything
# This maps folder names to which roles can access them
FOLDER_TO_ROLES = {
    "hr": ["hr", "executive"],
    "finance": ["finance", "executive"],
    "engineering": ["engineering", "executive"],
}

# Chunk settings
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Embedding dimension for Groq's embedding (we use a lightweight model)
# We'll use a simple sentence embedding approach
EMBEDDING_DIM = 1536  # Using OpenAI-compatible embedding size


# ── Simple embedding using Groq ──────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    """Get text embedding.

    We use a deterministic hash-based approach for demo purposes.
    In production, swap this for a proper embedding model like:
    - OpenAI text-embedding-3-small
    - sentence-transformers/all-MiniLM-L6-v2 (local, free)
    - Google text-embedding-004
    """
    import hashlib
    import math

    # Deterministic pseudo-embedding from text hash
    # REPLACE THIS with a real embedding model in production
    h = hashlib.sha256(text.encode()).digest()
    embedding = []
    for i in range(0, EMBEDDING_DIM * 4, 4):
        byte_idx = i % len(h)
        val = int.from_bytes(h[byte_idx:byte_idx+2], 'big') / 65535.0
        embedding.append(val * 2 - 1)  # normalize to [-1, 1]
    return embedding[:EMBEDDING_DIM]


def get_real_embedding(text: str) -> list[float]:
    """Production embedding using sentence-transformers.

    Uncomment and use this once you run:
        pip install sentence-transformers
    """
    # from sentence_transformers import SentenceTransformer
    # model = SentenceTransformer('all-MiniLM-L6-v2')
    # return model.encode(text).tolist()
    return get_embedding(text)  # fallback to demo embedding


# ── Qdrant setup ─────────────────────────────────────────────────────────────

def get_qdrant_client() -> QdrantClient:
    if not QDRANT_URL or not QDRANT_API_KEY:
        raise RuntimeError(
            "QDRANT_URL and QDRANT_API_KEY must be set in .env"
        )
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def setup_collection(client: QdrantClient, recreate: bool = False):
    """Create the Qdrant collection if it doesn't exist."""
    collections = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME in collections:
        if recreate:
            print(f"[qdrant] Deleting existing collection: {COLLECTION_NAME}")
            client.delete_collection(COLLECTION_NAME)
        else:
            print(f"[qdrant] Collection '{COLLECTION_NAME}' already exists")
            return

    print(f"[qdrant] Creating collection: {COLLECTION_NAME}")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )
    print(f"[qdrant] ✅ Collection created")


# ── Document loading ──────────────────────────────────────────────────────────

def load_documents_from_folder(docs_dir: str) -> list[dict]:
    """Load all documents from the docs/ folder structure.

    Returns list of dicts with:
        - content: raw text
        - filename: original filename
        - department: hr/finance/engineering
        - allowed_roles: which roles can access this doc
    """
    docs_path = Path(docs_dir)
    documents = []

    for folder_name, allowed_roles in FOLDER_TO_ROLES.items():
        folder_path = docs_path / folder_name
        if not folder_path.exists():
            print(f"[ingest] Warning: folder not found: {folder_path}")
            continue

        for file_path in folder_path.iterdir():
            if file_path.suffix not in {".txt", ".md", ".pdf", ".docx"}:
                continue

            print(f"[ingest] Loading: {file_path}")
            content = read_file(file_path)

            if content:
                documents.append({
                    "content": content,
                    "filename": file_path.name,
                    "department": folder_name,
                    "allowed_roles": allowed_roles,
                    "source": str(file_path),
                })

    print(f"[ingest] Loaded {len(documents)} documents")
    return documents


def read_file(file_path: Path) -> Optional[str]:
    """Read file content based on type."""
    try:
        if file_path.suffix in {".txt", ".md"}:
            return file_path.read_text(encoding="utf-8")
        elif file_path.suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            return "\n".join(page.extract_text() for page in reader.pages)
        elif file_path.suffix == ".docx":
            from docx import Document
            doc = Document(str(file_path))
            return "\n".join(para.text for para in doc.paragraphs)
    except Exception as e:
        print(f"[ingest] Error reading {file_path}: {e}")
    return None


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_documents(documents: list[dict]) -> list[dict]:
    """Split documents into chunks for embedding.

    Each chunk inherits the role metadata from its parent document.
    This is the key RBAC mechanism — role metadata travels with every chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    chunks = []
    for doc in documents:
        text_chunks = splitter.split_text(doc["content"])
        for i, chunk_text in enumerate(text_chunks):
            chunks.append({
                "id": str(uuid.uuid4()),
                "text": chunk_text,
                "filename": doc["filename"],
                "department": doc["department"],
                "allowed_roles": doc["allowed_roles"],  # ← RBAC metadata
                "source": doc["source"],
                "chunk_index": i,
            })

    print(f"[ingest] Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks


# ── Indexing into Qdrant ──────────────────────────────────────────────────────

def index_chunks(client: QdrantClient, chunks: list[dict], batch_size: int = 20):
    """Embed and store chunks in Qdrant with role metadata.

    The allowed_roles field is stored as payload alongside the vector.
    At query time, we filter by this field BEFORE retrieval — that's RBAC.
    """
    print(f"[ingest] Indexing {len(chunks)} chunks into Qdrant...")

    points = []
    for i, chunk in enumerate(chunks):
        embedding = get_real_embedding(chunk["text"])

        point = PointStruct(
            id=chunk["id"],
            vector=embedding,
            payload={
                "text": chunk["text"],
                "filename": chunk["filename"],
                "department": chunk["department"],
                "allowed_roles": chunk["allowed_roles"],  # ← stored for filtering
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
            }
        )
        points.append(point)

        # Upload in batches
        if len(points) >= batch_size:
            client.upsert(collection_name=COLLECTION_NAME, points=points)
            print(f"[ingest] Indexed batch {i // batch_size + 1} ({i + 1}/{len(chunks)})")
            points = []

    # Upload remaining
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)

    print(f"[ingest] ✅ Indexed {len(chunks)} chunks successfully")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_ingestion(docs_dir: str = None, recreate: bool = False):
    """Run the full ingestion pipeline."""
    if not docs_dir:
        docs_dir = os.path.join(os.path.dirname(__file__), "..", "docs")

    print("\n" + "="*50)
    print("  KnowHub — Document Ingestion Pipeline")
    print("="*50 + "\n")

    # 1. Connect to Qdrant
    client = get_qdrant_client()
    print(f"[qdrant] Connected to {QDRANT_URL}")

    # 2. Setup collection
    setup_collection(client, recreate=recreate)

    # 3. Load documents
    documents = load_documents_from_folder(docs_dir)
    if not documents:
        print("[ingest] No documents found. Add files to docs/ folder.")
        return

    # 4. Chunk documents
    chunks = chunk_documents(documents)

    # 5. Index into Qdrant
    index_chunks(client, chunks)

    # 6. Verify
    count = client.count(collection_name=COLLECTION_NAME)
    print(f"\n[qdrant] Total vectors in collection: {count.count}")
    print("\n✅ Ingestion complete!\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate collection")
    args = parser.parse_args()
    run_ingestion(recreate=args.recreate)
