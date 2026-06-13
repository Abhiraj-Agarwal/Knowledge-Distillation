# =============================================================================
# rag/__init__.py
# =============================================================================
# PURPOSE:
#   Makes the `rag` directory a Python package, enabling imports like:
#       from rag.rag_pipeline import build_rag_chain
#       from rag.knowledge_base import build_knowledge_base
#
# MODULES INSIDE rag/:
#   knowledge_base.py  — Builds the FAISS vector store from Finance + metrics
#   retriever.py       — Wraps FAISS store with a LangChain retriever
#   rag_pipeline.py    — Full RAG chain: retrieve → augment → Gemini generate
#
# THE RAG ARCHITECTURE:
#   User Question
#       ↓
#   Embed with sentence-transformers/all-MiniLM-L6-v2
#       ↓
#   FAISS similarity search → top-4 relevant chunks
#       ↓
#   Build augmented prompt (question + retrieved context)
#       ↓
#   Google Gemini 1.5 Flash generates grounded answer
#       ↓
#   Return answer + source documents
# =============================================================================
