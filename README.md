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
