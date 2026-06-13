# Knowledge Distillation — Finance Domain 🧠

A production-grade Knowledge Distillation pipeline that compresses a large GPT-2 Medium teacher (354M params) into a smaller custom GPT-2 student (~85M params) using the Finance-Instruct-500k dataset — then wraps everything in a full-stack AI system with RAG, LangGraph, MCP, and a FastAPI + Streamlit deployment.

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     USER INTERFACES                             │
│  Streamlit Dashboard (port 8501) │ FastAPI REST (port 8000)     │
│                   MCP Server (Claude Desktop)                   │
└────────────────────────┬────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                   LANGGRAPH AGENT                               │
│  intent_classifier → [inference|compare|rag|metrics] → synth   │
└────────────┬──────────────────────────┬────────────────────────┘
             │                          │
┌────────────▼──────────┐  ┌───────────▼──────────────────────────┐
│    GPT-2 MODELS       │  │         RAG PIPELINE                 │
│  Teacher (354M, ❄️)   │  │  FAISS + sentence-transformers       │
│  Student (~85M, 🔥)   │  │  + Google Gemini 1.5 Flash           │
└───────────────────────┘  └──────────────────────────────────────┘
             │
┌────────────▼──────────────────────────────────────────────────┐
│                  DISTILLATION TRAINING                        │
│   L = α × KL(soft targets) + (1-α) × CE(hard labels)        │
│   α=0.7 | T=3.0 | AdamW | AMP | W&B tracking                 │
└───────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone <repo-url>
cd PROJ1-Knowledge-distillation
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY and WANDB_API_KEY
```

### 3. Run any phase

```bash
# Quick sanity check (all phases, fast):
python pipeline.py --phase 1   # Setup check
python pipeline.py --phase 2   # Dataset verification
python pipeline.py --phase 5 --test  # 5-batch training test

# Full training (GPU recommended):
python pipeline.py --phase 5

# Evaluate:
python pipeline.py --phase 6

# Deploy:
python pipeline.py --serve
```

---

## 📁 Project Structure

```
PROJ1-Knowledge distillation/
│
├── core/                    # Shared modules (config, utils, data, models)
│   ├── config.py            # Single source of truth for all hyperparameters
│   ├── utils.py             # Logging, seeding, PNG management
│   ├── data.py              # Dataset loading, tokenization, DataLoaders
│   ├── models.py            # Teacher + student model definitions
│   ├── distillation.py      # KD loss function + training loop (W&B)
│   └── evaluation.py        # Perplexity, latency, chart generation
│
├── phase1_setup.py          # Environment setup verification
├── phase2_data.py           # Dataset loading and tokenization
├── phase3_teacher.py        # Teacher model setup (GPT-2 Medium, frozen)
├── phase4_student.py        # Student model definition
├── phase5_distillation.py   # KD training loop entry point
├── phase6_evaluation.py     # Evaluation + chart generation
│
├── rag/                     # Retrieval-Augmented Generation
│   ├── knowledge_base.py    # FAISS vector store builder
│   └── rag_pipeline.py      # Full RAG chain (retrieve → Gemini → answer)
│
├── agents/                  # LangGraph multi-step reasoning agent
│   ├── tools.py             # LangChain tool definitions
│   ├── nodes.py             # Graph node functions + AgentState
│   └── graph.py             # StateGraph definition + compilation
│
├── mcp_server/              # Model Context Protocol server
│   └── server.py            # FastMCP server (tools + resources)
│
├── api/                     # FastAPI REST deployment
│   ├── schemas.py           # Pydantic request/response models
│   ├── main.py              # FastAPI app factory + lifespan
│   └── routes/
│       ├── inference.py     # POST /generate, POST /compare
│       ├── rag.py           # POST /ask, POST /agent
│       └── metrics.py       # GET /health, GET /metrics, GET /config
│
├── streamlit_app/           # Streamlit dashboard
│   └── app.py               # 6-page dashboard (home/generate/compare/ask/agent/metrics)
│
├── pipeline.py              # Single CLI entry point for everything
├── requirements.txt         # All dependencies
├── .env.example             # Environment variable template
├── Dockerfile               # Production container
└── outputs/                 # Generated at runtime
    ├── plots/               # PNG charts (evaluation_accuracy.png, etc.)
    ├── logs/                # Training logs
    └── results.json         # Evaluation metrics (used by RAG)
```

---

## 🧪 Knowledge Distillation

### The Core Idea

Instead of training the student only on ground-truth labels (*hard targets*), KD also trains it on the **teacher's probability distributions** (*soft targets*). These soft targets carry richer semantic information than one-hot labels.

### The Loss Function

```
L_total = α × L_KL(soft) + (1 - α) × L_CE(hard)

L_KL = KL_div(student_probs_T, teacher_probs_T) × T²
L_CE = cross_entropy(student_logits, true_labels)

α = 0.7 (70% soft targets, 30% hard labels)
T = 3.0 (temperature — softens distributions to reveal "dark knowledge")
```

### Architecture Comparison

| Dimension | Teacher (frozen) | Student (trained) |
|---|---|---|
| Model | GPT-2 Medium | Custom GPT-2 |
| Parameters | 354.8M | ~85M |
| Layers | 24 | 6 |
| Hidden dim | 1024 | 512 |
| Attention heads | 16 | 8 |
| Vocabulary | 50,257 | 50,257 |
| Compression | — | ~76% fewer params |

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/generate` | Student model text generation |
| `POST` | `/compare` | Teacher vs student side-by-side |
| `POST` | `/ask` | RAG-powered Q&A (Gemini + FAISS) |
| `POST` | `/agent` | LangGraph multi-step reasoning |
| `GET` | `/health` | Server health + model status |
| `GET` | `/metrics` | Full evaluation results |
| `GET` | `/config` | Hyperparameter configuration |
| `GET` | `/docs` | Swagger UI |

---

## 🤖 LangGraph Agent

The agent automatically classifies user intent and routes to the appropriate tool:

```
Query → Intent Classifier → [inference | compare | metrics | rag] → Synthesize → Response
```

**Run via CLI:**
```bash
python pipeline.py --agent "How much faster is the student model?"
```

---

## 🔌 MCP Server

Exposes your models as MCP tools for Claude Desktop or any MCP client:

**Tools:** `generate_financial_text`, `compare_teacher_student`  
**Resources:** `knowledge-distillation://metrics`, `knowledge-distillation://config`, `knowledge-distillation://student-info`

```bash
python mcp_server/server.py
```

---

## 🐳 Docker

```bash
# Build:
docker build -t kd-finance-api .

# Run:
docker run -p 8000:8000 \
  -e GOOGLE_API_KEY=your_key \
  -v $(pwd)/best_student_checkpoint.pt:/app/best_student_checkpoint.pt:ro \
  kd-finance-api
```

---

## 🔧 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | ✅ Yes | Google Gemini API key (for RAG + agent) |
| `WANDB_API_KEY` | ⚠️ Optional | W&B experiment tracking |
| `WANDB_ENTITY` | ⚠️ Optional | W&B username/team |
| `HF_TOKEN` | ❌ No | Only for gated HuggingFace models |

---

## 📈 Chart Management

All generated PNG charts use a **delete-before-create** pattern via `core/utils.save_plot()`:
- Old file is **deleted** before the new one is written
- Charts are **always the latest results** — stale files never accumulate
- Chart paths are configured in `core/config.py`

---

## 🛠 Tech Stack

| Category | Technology |
|---|---|
| Deep Learning | PyTorch, HuggingFace Transformers |
| Dataset | Finance-Instruct-500k (HuggingFace Hub) |
| Experiment Tracking | Weights & Biases |
| LLM Orchestration | LangChain, LangGraph |
| LLM Backend | Google Gemini 1.5 Flash |
| Vector Store | FAISS, sentence-transformers |
| Protocol | Model Context Protocol (MCP) |
| API | FastAPI, Uvicorn, Pydantic |
| Dashboard | Streamlit |
| Deployment | Docker |
