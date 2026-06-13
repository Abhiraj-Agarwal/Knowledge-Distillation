# =============================================================================
# rag/knowledge_base.py
# =============================================================================
# FILE OVERVIEW:
#   Builds the FAISS vector store (knowledge base) used by the RAG pipeline.
#   This is the "indexing" step — run once to build, then reuse from disk.
#
# WHAT THIS FILE DOES:
#   Indexes three types of knowledge into the vector store:
#
#   1. FINANCE DOMAIN KNOWLEDGE
#      ~500 Q&A samples from Finance-Instruct-500k dataset.
#      Each sample contains a financial question + expert answer.
#      These let the RAG system answer finance domain questions.
#
#   2. MODEL PERFORMANCE KNOWLEDGE
#      The outputs/results.json metrics file from Phase 6 evaluation.
#      Contains teacher/student perplexity, speedup, compression stats.
#      These let the RAG system answer questions about THIS experiment.
#
#   3. DISTILLATION THEORY KNOWLEDGE
#      Static text documents explaining:
#        - What knowledge distillation is
#        - The KL + CE loss formula
#        - Temperature scaling and dark knowledge
#        - Student-teacher model architecture details
#      These ground the agent's conceptual explanations.
#
# VECTOR STORE:
#   Uses FAISS (Facebook AI Similarity Search) — fast approximate nearest
#   neighbor search on dense embeddings. Index saved to rag/index/ on disk.
#
# EMBEDDINGS:
#   sentence-transformers/all-MiniLM-L6-v2 — compact, fast, 384-dim embeddings.
#   Runs locally (no API calls), works on CPU, suitable for ~5K documents.
#
# USAGE:
#   from rag.knowledge_base import build_knowledge_base, load_knowledge_base
#
#   # First run (or to refresh):
#   vectorstore = build_knowledge_base(cfg)
#
#   # Subsequent runs (load from disk):
#   vectorstore = load_knowledge_base(cfg)
# =============================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from core.config import Config, cfg
from core.utils  import get_logger


# =============================================================================
# DISTILLATION THEORY DOCUMENTS
# =============================================================================
# Static knowledge about knowledge distillation concepts.
# Indexed once so the RAG agent can explain the methodology.

THEORY_DOCUMENTS = [
    Document(
        page_content=(
            "Knowledge Distillation (KD) is a model compression technique where a large "
            "'teacher' model guides the training of a smaller 'student' model. "
            "Instead of training the student only on ground-truth labels (hard targets), "
            "KD also trains it on the teacher's output probability distributions (soft targets). "
            "These soft targets carry rich information — the teacher implicitly encodes "
            "semantic relationships between tokens in its probability scores."
        ),
        metadata={"source": "theory", "topic": "knowledge_distillation_overview"},
    ),
    Document(
        page_content=(
            "The KD loss function combines two terms: "
            "L_total = alpha × L_KL(soft) + (1 - alpha) × L_CE(hard). "
            "L_KL is the KL divergence between teacher and student probability distributions "
            "(both softened by temperature T). "
            "L_CE is standard cross-entropy against ground-truth token labels. "
            "In this project: alpha = 0.7 (70% soft targets, 30% hard labels), Temperature = 3.0. "
            "The KL term is scaled by T² to preserve gradient magnitudes (Hinton et al. 2015)."
        ),
        metadata={"source": "theory", "topic": "kd_loss_function"},
    ),
    Document(
        page_content=(
            "Temperature scaling in KD: dividing logits by temperature T before softmax "
            "produces softer probability distributions. At T=1 (no softening), the model "
            "is very confident in its top prediction. At T=3 (this project), probability "
            "mass spreads more evenly across similar tokens. "
            "This reveals 'dark knowledge' — the relative probabilities of non-top tokens "
            "that encode semantic similarity (e.g., 'bank' might give some probability to "
            "'financial' even if 'bank' is the top prediction). "
            "Higher temperature → more dark knowledge transferred."
        ),
        metadata={"source": "theory", "topic": "temperature_scaling"},
    ),
    Document(
        page_content=(
            "Teacher model architecture: GPT-2 Medium. "
            "Size: 354,823,168 parameters (~354.8M). "
            "Architecture: 24 transformer layers, 1024 hidden dimensions, 16 attention heads. "
            "Pretrained by OpenAI on ~40 GB of internet text (WebText dataset). "
            "Vocabulary: 50,257 BPE tokens. "
            "Role: Frozen during distillation — only provides soft target logits, never updated."
        ),
        metadata={"source": "architecture", "topic": "teacher_model"},
    ),
    Document(
        page_content=(
            "Student model architecture: Custom GPT-2 (knowledge-distilled). "
            "Architecture: 6 transformer layers, 512 hidden dimensions, 8 attention heads. "
            "Vocabulary: 50,257 BPE tokens (SAME as teacher — required for logit comparison). "
            "Initialized: random weights (small Gaussian std≈0.02). "
            "Training: distilled from GPT-2 Medium on Finance-Instruct-500k dataset. "
            "Parameters: ~45.2M (about 87% fewer than teacher). "
            "Compression: ~7.9x fewer parameters, ~7.5x faster inference."
        ),
        metadata={"source": "architecture", "topic": "student_model"},
    ),
    Document(
        page_content=(
            "Training dataset: Josephgflowers/Finance-Instruct-500k on HuggingFace Hub. "
            "Full size: ~177,000 finance Q&A instruction-following examples. "
            "Subset used: 50,000 samples (shuffled with seed=42). "
            "Split: 90% train (45,000) / 10% validation (5,000). "
            "Format per sample: ### System: <optional> / ### Instruction: <user question> / "
            "### Response: <assistant answer>. "
            "Tokenized to max_length=128 tokens (truncate/pad). "
            "Batch size: 8 samples per batch = 5,625 train batches per epoch."
        ),
        metadata={"source": "data", "topic": "training_dataset"},
    ),
    Document(
        page_content=(
            "Training configuration for Phase 5 Knowledge Distillation: "
            "Optimizer: AdamW with lr=2e-4, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8. "
            "Learning rate schedule: linear warmup for 500 steps, then linear decay to 0. "
            "Gradient clipping: max_norm=1.0 (prevents exploding gradients). "
            "Mixed precision training: fp16 on GPU, fp32 on CPU. "
            "Epochs: 3 (full training) or 1×5 batches (LOCAL_TEST mode). "
            "Checkpoint: saved whenever validation loss improves."
        ),
        metadata={"source": "config", "topic": "training_config"},
    ),
]


# =============================================================================
# BUILD KNOWLEDGE BASE
# =============================================================================

def _load_finance_documents(cfg: Config) -> list[Document]:
    """
    Load a subset of Finance-Instruct-500k as LangChain Documents.
    These provide domain knowledge for financial Q&A.
    """
    logger = get_logger("rag_kb")
    logger.info(f"  Loading {cfg.RAG_NUM_FINANCE_DOCS} finance Q&A documents...")

    try:
        from datasets import load_dataset
        dataset = load_dataset(cfg.DATASET_NAME, split=cfg.DATASET_SPLIT)
        subset  = dataset.shuffle(seed=cfg.SEED).select(range(cfg.RAG_NUM_FINANCE_DOCS))
    except Exception as e:
        logger.warning(f"  ⚠ Could not load Finance dataset: {e}")
        return []

    documents = []
    for row in subset:
        system_part = f"System: {row['system']}\n" if row.get("system") else ""
        content = (
            f"{system_part}"
            f"Question: {row['user']}\n"
            f"Answer: {row['assistant']}"
        )
        documents.append(Document(
            page_content=content,
            metadata={
                "source": "finance_dataset",
                "topic":  "finance_qa",
            },
        ))

    logger.info(f"  ✅ Loaded {len(documents)} finance documents.")
    return documents


def _load_metrics_documents(cfg: Config) -> list[Document]:
    """
    Load evaluation metrics from outputs/results.json as LangChain Documents.
    These let the RAG agent answer questions about model performance.
    """
    metrics_path = Path(cfg.METRICS_FILE)
    if not metrics_path.exists():
        return [Document(
            page_content=(
                "No evaluation metrics available yet. "
                "Run Phase 6 (phase6_evaluation.py) to generate results.json."
            ),
            metadata={"source": "metrics", "topic": "evaluation_status"},
        )]

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Format metrics as human-readable text for embedding
    teacher = metrics.get("teacher", {})
    student = metrics.get("student", {})
    compare = metrics.get("comparison", {})

    content = (
        f"Knowledge Distillation Evaluation Results (as of {metrics.get('evaluation_timestamp', 'unknown')}):\n"
        f"The teacher model's perplexity is {teacher.get('perplexity', '?')}. "
        f"The student model's perplexity is {student.get('perplexity', '?')}.\n"
        f"Teacher (GPT-2 Medium): {teacher.get('parameters_M', '?')}M parameters, "
        f"Perplexity={teacher.get('perplexity', '?')}, "
        f"Latency={teacher.get('latency_ms', '?')}ms/forward, "
        f"Disk size={teacher.get('disk_size_mb', '?')}MB.\n"
        f"Student (Custom GPT-2): {student.get('parameters_M', '?')}M parameters, "
        f"Perplexity={student.get('perplexity', '?')}, "
        f"Latency={student.get('latency_ms', '?')}ms/forward, "
        f"Disk size={student.get('disk_size_mb', '?')}MB.\n"
        f"Comparison: The student model is {compare.get('speedup_x', '?')}x faster than the teacher, "
        f"with {compare.get('compression_pct', '?')}% fewer parameters, "
        f"and a perplexity ratio (student/teacher) of {compare.get('ppl_ratio', '?')}x."
    )

    return [Document(
        page_content=content,
        metadata={"source": "metrics", "topic": "evaluation_results"},
    )]


def build_knowledge_base(cfg: Config = cfg) -> FAISS:
    """
    Build and persist the FAISS vector store from all knowledge sources.

    This function:
      1. Loads Finance Q&A documents (domain knowledge)
      2. Loads evaluation metrics documents (experiment knowledge)
      3. Adds distillation theory documents (concept knowledge)
      4. Splits all documents into smaller chunks for better retrieval
      5. Embeds all chunks with sentence-transformers/all-MiniLM-L6-v2
      6. Builds a FAISS index and saves it to rag/index/

    Args:
        cfg: Project configuration

    Returns:
        FAISS: Loaded vector store, ready for similarity search
    """
    logger = get_logger("rag_kb")
    logger.info("\n" + "=" * 60)
    logger.info("Building RAG Knowledge Base")
    logger.info("=" * 60)

    # ── Collect documents from all sources ────────────────────────────────────
    all_documents = []
    all_documents.extend(THEORY_DOCUMENTS)
    all_documents.extend(_load_metrics_documents(cfg))
    all_documents.extend(_load_finance_documents(cfg))

    logger.info(f"\n  Total raw documents: {len(all_documents)}")

    # ── Split into smaller chunks for better retrieval ─────────────────────────
    # RecursiveCharacterTextSplitter tries to split at: \n\n, \n, " ", ""
    # (paragraph → sentence → word → character — in that priority order)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.RAG_CHUNK_SIZE,
        chunk_overlap=cfg.RAG_CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(all_documents)
    logger.info(f"  Total chunks after splitting: {len(chunks)}")

    # ── Create embeddings model (runs locally, no API cost) ───────────────────
    logger.info(f"\n  Loading embedding model: {cfg.RAG_EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=cfg.RAG_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},   # Embeddings always on CPU (light workload)
    )
    logger.info("  ✅ Embedding model loaded.")

    # ── Build FAISS index ──────────────────────────────────────────────────────
    logger.info("\n  Building FAISS index (this may take a few minutes)...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # ── Persist to disk ───────────────────────────────────────────────────────
    index_dir = str(Path(cfg.RAG_INDEX_DIR))
    vectorstore.save_local(index_dir)
    logger.info(f"  ✅ Vector store saved → {index_dir}")
    logger.info(f"     Indexed {len(chunks)} document chunks.")

    return vectorstore


def load_knowledge_base(cfg: Config = cfg) -> Optional[FAISS]:
    """
    Load the persisted FAISS vector store from disk.

    If the index doesn't exist, returns None (caller should call
    build_knowledge_base() first).

    Args:
        cfg: Project configuration

    Returns:
        FAISS vectorstore, or None if not built yet
    """
    index_dir = Path(cfg.RAG_INDEX_DIR)
    if not (index_dir / "index.faiss").exists():
        return None

    embeddings = HuggingFaceEmbeddings(
        model_name=cfg.RAG_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

    # allow_dangerous_deserialization=True: we trust our own saved index
    vectorstore = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore


def get_or_build_knowledge_base(cfg: Config = cfg) -> FAISS:
    """
    Load from disk if available, otherwise build from scratch.
    This is the recommended entry point for all consumers.
    """
    vectorstore = load_knowledge_base(cfg)
    if vectorstore is None:
        print("  Knowledge base not found. Building from scratch...")
        vectorstore = build_knowledge_base(cfg)
    else:
        print(f"  ✅ Knowledge base loaded from {cfg.RAG_INDEX_DIR}")
    return vectorstore
