# =============================================================================
# rag/rag_pipeline.py
# =============================================================================
# FILE OVERVIEW:
#   The complete RAG (Retrieval-Augmented Generation) pipeline.
#   Combines FAISS similarity search with Google Gemini generation to produce
#   grounded, accurate answers about:
#     - Financial concepts (from the Finance-Instruct-500k dataset)
#     - Model performance (from outputs/results.json)
#     - Distillation methodology (from embedded theory documents)
#
# ARCHITECTURE:
#   User Question
#       ↓
#   HuggingFace Embeddings (MiniLM-L6-v2, local, no API)
#       ↓
#   FAISS similarity search → top-K most relevant chunks
#       ↓
#   Prompt template: [System instruction] + [Retrieved context] + [Question]
#       ↓
#   Google Gemini 1.5 Flash → grounded answer
#       ↓
#   Return: {"answer": ..., "sources": [...], "question": ...}
#
# WHY RAG?
#   Pure Gemini generation can hallucinate experiment-specific details.
#   RAG grounds the answer in your actual training logs, evaluation results,
#   and finance domain knowledge — making answers factual and verifiable.
#
# USAGE:
#   from rag.rag_pipeline import build_rag_chain, ask_rag
#
#   chain = build_rag_chain(cfg)
#   result = ask_rag(chain, "What is the perplexity of the student model?")
#   print(result["answer"])
# =============================================================================

from __future__ import annotations

from typing import Optional

# NOTE: langchain_classic must be imported before langchain_google_genai —
# the reverse order segfaults on Windows due to a native-extension init
# conflict between langchain_classic and grpc/protobuf (used by genai).
from langchain_classic.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS

from core.config import Config, cfg
from core.utils  import get_logger
from rag.knowledge_base import get_or_build_knowledge_base


# =============================================================================
# PROMPT TEMPLATE
# =============================================================================
# The prompt instructs Gemini to:
#   1. Be a finance + AI expert
#   2. Use ONLY the provided context (no hallucination)
#   3. Admit uncertainty rather than guessing

RAG_PROMPT_TEMPLATE = """You are an expert AI research assistant specializing in:
  - Knowledge Distillation and model compression techniques
  - Natural Language Processing and large language models
  - Financial markets, investment concepts, and financial analysis

Use the following retrieved context to answer the question accurately.
If the answer is not clearly in the context, say "I don't have enough information 
to answer that accurately" — do NOT guess or fabricate details.

RETRIEVED CONTEXT:
{context}

QUESTION: {question}

ANSWER (be specific, use numbers and facts from the context where available):"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# =============================================================================
# BUILD RAG CHAIN
# =============================================================================

def build_rag_chain(cfg: Config = cfg) -> RetrievalQA:
    """
    Build the full RAG chain: retriever + Gemini LLM.

    The chain implements:
      query → retrieve top-K docs → build prompt → Gemini → answer

    This function loads the vector store (or builds it if not present),
    configures the retriever with the correct K value, and wraps everything
    in a LangChain RetrievalQA chain.

    Args:
        cfg: Project configuration (contains GOOGLE_API_KEY, GEMINI_MODEL, etc.)

    Returns:
        RetrievalQA: A chain that can be called with {"query": "..."}

    Raises:
        ValueError: If GOOGLE_API_KEY is not set
    """
    logger = get_logger("rag")

    if not cfg.GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is not set.\n"
            "Add it to your .env file: GOOGLE_API_KEY=your_key_here\n"
            "Get a free key at: https://aistudio.google.com/apikey"
        )

    logger.info("\n  Building RAG chain...")

    # ── Step 1: Load or build vector store ────────────────────────────────────
    vectorstore = get_or_build_knowledge_base(cfg)

    # ── Step 2: Create retriever ───────────────────────────────────────────────
    # search_kwargs={"k": cfg.RAG_TOP_K} → return top-4 most similar chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": cfg.RAG_TOP_K},
    )
    logger.info(f"  ✅ Retriever configured (top_k={cfg.RAG_TOP_K}).")

    # ── Step 3: Create Google Gemini LLM ─────────────────────────────────────
    # gemini-1.5-flash: fast, cost-effective, supports up to 1M context tokens
    # temperature=0.3: low randomness → more factual, less creative
    llm = ChatGoogleGenerativeAI(
        model=cfg.GEMINI_MODEL,
        google_api_key=cfg.GOOGLE_API_KEY,
        temperature=cfg.GEMINI_TEMP,
        convert_system_message_to_human=True,   # Required for some Gemini models
        max_retries=1,   # Fail fast on 429/quota errors instead of retrying for ~30-60s
        timeout=20,
    )
    logger.info(f"  ✅ Gemini LLM configured: {cfg.GEMINI_MODEL} (temp={cfg.GEMINI_TEMP}).")

    # ── Step 4: Build RetrievalQA chain ───────────────────────────────────────
    # chain_type="stuff": concatenate all retrieved docs into one context string
    # (simplest approach, works well for our relatively short documents)
    # return_source_documents=True: include retrieved docs in the output
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    logger.info("  ✅ RAG chain ready.")

    return chain


# =============================================================================
# QUERY INTERFACE
# =============================================================================

def ask_rag(chain: RetrievalQA, question: str) -> dict:
    """
    Ask a question using the RAG chain and return a structured response.

    Args:
        chain:    The built RetrievalQA chain (from build_rag_chain())
        question: The user's question (natural language)

    Returns:
        dict with keys:
          - "question":  The original question
          - "answer":    Gemini's grounded answer
          - "sources":   List of source metadata dicts
          - "num_sources": Number of retrieved documents
    """
    result = chain.invoke({"query": question})

    # Extract source documents for transparency
    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "content_preview": doc.page_content[:150] + "...",
            "source":  doc.metadata.get("source", "unknown"),
            "topic":   doc.metadata.get("topic",  "unknown"),
        })

    return {
        "question":    question,
        "answer":      result.get("result", "No answer generated."),
        "sources":     sources,
        "num_sources": len(sources),
    }


# =============================================================================
# STANDALONE DEMO — Run this file directly to test RAG
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("RAG Pipeline — Interactive Demo")
    print("=" * 60)

    print("\nBuilding RAG chain...")
    chain = build_rag_chain(cfg)

    demo_questions = [
        "What is the perplexity of the student model compared to the teacher?",
        "How does temperature scaling work in knowledge distillation?",
        "What are the key differences between the teacher and student architectures?",
        "What is a P/E ratio and how is it used in investment analysis?",
        "How much faster is the student model than the teacher?",
    ]

    for i, question in enumerate(demo_questions, 1):
        print(f"\n{'─' * 60}")
        print(f"Q{i}: {question}")
        print(f"{'─' * 60}")
        result = ask_rag(chain, question)
        print(f"Answer: {result['answer']}")
        print(f"\nSources used ({result['num_sources']}):")
        for src in result["sources"]:
            print(f"  [{src['source']}] {src['topic']}: {src['content_preview']}")

    print("\n" + "=" * 60)
    print("✅ RAG demo complete.")
