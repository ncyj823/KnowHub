# KnowHub

**Enterprise RAG with Role-Based Access Control**

An AI-powered knowledge base system that combines Retrieval-Augmented Generation (RAG) with role-based access control (RBAC). Built to demonstrate production-grade patterns that most RAG tutorials skip.

## The Problem

Most RAG chatbots are "dumb" — they retrieve and answer without access control. In enterprise settings, this is a liability:
- An engineer shouldn't see HR salary data
- Finance shouldn't see security architecture details
- Everyone needs to see only what their role allows

**KnowHub solves this** by embedding role metadata at ingestion time and filtering at retrieval time.

## How It Works
Company Documents (HR, Finance, Engineering)
↓ [Day 1: Ingestion]
Split into chunks + embed + tag with allowed_roles
↓ [Stored in Qdrant]
User logs in as "engineer"
↓ [Day 2: Retrieval + RBAC]
Query filtered by role → LLM response
↓ [Result]
Engineer sees only engineering-relevant answers


## Tech Stack

- **Vector DB**: Qdrant Cloud (semantic search)
- **Embeddings**: Sentence Transformers (local, free)
- **LLM**: Groq (llama-3.3-70b, fast + cheap)
- **Backend**: FastAPI
- **Auth**: JWT (role-based)
- **Evaluation**: Ragas (faithfulness, context recall)
- **Tracing**: LangSmith

## Getting Started

### Prerequisites
- Python 3.11+
- Qdrant Cloud account (free tier)
- Groq API key
- LangSmith API key

### Setup

```bash
# Clone repo
git clone https://github.com/ncyj823/KnowHub.git
cd KnowHub

# Install dependencies
pip install -r requirements.txt

# Create .env (copy and fill in your keys)
cp .env.example .env
# Edit .env with your API keys

# Run ingestion pipeline
python ingestion/ingest.py

# Start API server (Day 2+)
cd api
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Project Structure

KnowHub/
├── ingestion/
│ └── ingest.py # Document loading, chunking, embedding, Qdrant indexing
├── retrieval/
│ └── retriever.py # (Day 2) Query + RBAC filtering
├── auth/
│ └── jwt_auth.py # (Day 2) JWT token generation
├── guardrails/
│ └── pii_filter.py # (Day 3) PII detection, out-of-scope detection
├── api/
│ └── main.py # (Day 2) FastAPI endpoints
├── evals/
│ └── ragas_eval.py # (Day 3) Evaluation with Ragas
├── docs/
│ ├── hr/
│ ├── finance/
│ └── engineering/ # Sample company documents (demo data)
├── requirements.txt
└── README.md


## Why This Project?

Most people build basic RAG chatbots. This project demonstrates:

1. **Production patterns** — RBAC, chunking strategy, metadata tagging
2. **Semantic search** — vector embeddings and similarity
3. **Access control** — role-based filtering at retrieval time
4. **Evaluation** — using Ragas to measure RAG quality
5. **Deployment** — moving from local to cloud (Azure)

This is the kind of system enterprises actually deploy and pay for.

## Roadmap

- [ ] Day 2: Retrieval + JWT auth + FastAPI
- [ ] Day 3: Guardrails + Ragas evals
- [ ] Day 4: Azure Container Apps deployment
- [ ] Day 5+: Cost monitoring + production hardening

## Author

Built by [Nancy Jha](https://github.com/ncyj823) as a production-grade RAG project for internship preparation.

---

**Current Status**: Day 1/4 complete. Ingestion pipeline live and tested with Qdrant Cloud.
