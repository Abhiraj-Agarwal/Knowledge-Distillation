# =============================================================================
# agents/__init__.py
# =============================================================================
# PURPOSE:
#   Makes the `agents` directory a Python package.
#
# MODULES INSIDE agents/:
#   tools.py  — LangChain tools: generate text, compare models, get metrics, RAG search
#   nodes.py  — Individual LangGraph node functions (one per graph node)
#   graph.py  — LangGraph StateGraph: defines nodes, edges, and routing logic
#
# THE LANGGRAPH AGENT ARCHITECTURE:
#
#   [START]
#      ↓
#   [intent_classifier]  ← classifies user intent from the query
#      ↓          ↓         ↓           ↓
#   [run_inference] [compare] [rag_query] [get_metrics]
#      ↓          ↓         ↓           ↓
#              [synthesize_response]
#                    ↓
#                  [END]
#
# SUPPORTED INTENTS:
#   "inference"  → Generate financial text with the student model
#   "compare"    → Run same prompt on teacher + student, show both
#   "rag"        → Answer a knowledge question using RAG
#   "metrics"    → Return current evaluation results
#   "general"    → General distillation knowledge question via RAG
# =============================================================================
