# =============================================================================
# agents/nodes.py
# =============================================================================
# FILE OVERVIEW:
#   Individual node functions for the LangGraph StateGraph agent.
#   Each function represents one "step" in the reasoning graph — it receives
#   the current agent state, performs one action, and returns updated state.
#
# WHAT IS A NODE?
#   In LangGraph, a node is a Python function with signature:
#       def node_fn(state: AgentState) -> AgentState:
#   It receives the full current state dict and returns a (partial) update
#   that gets merged into the state before the next node runs.
#
# NODES DEFINED:
#   intent_classifier_node() — Uses Gemini to classify user intent
#   inference_node()          — Run student model text generation
#   compare_node()            — Run teacher + student, show both
#   rag_node()                — Answer via RAG pipeline
#   metrics_node()            — Return evaluation metrics
#   synthesize_node()         — Final polish/formatting of the response
#
# AGENT STATE SCHEMA:
#   {
#     "query":       str,   # User's original question
#     "intent":      str,   # Classified intent: "inference"|"compare"|"rag"|"metrics"
#     "tool_output": str,   # Raw output from the selected tool
#     "response":    str,   # Final formatted response
#     "error":       str,   # Error message if something failed
#   }
#
# USAGE:
#   These nodes are registered into the graph in agents/graph.py.
#   Do not call them directly — the LangGraph runtime invokes them.
# =============================================================================

from __future__ import annotations

from typing import TypedDict, Annotated
import operator

# NOTE: langchain_classic.chains must be fully resolved (via a `from ... import`,
# which triggers its lazy-loading machinery) before langchain_google_genai is
# imported — otherwise this segfaults on Windows due to a native-extension init
# conflict between langchain_classic and grpc/protobuf (used by genai). A bare
# `import langchain_classic` is NOT sufficient.
from langchain_classic.chains import RetrievalQA  # noqa: F401 (forces safe import order)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from core.config import Config, cfg
from core.utils  import get_logger, load_json
from agents.tools import (
    generate_financial_text,
    compare_teacher_student,
    get_model_metrics,
    search_knowledge_base,
)

logger = get_logger("agent_nodes")


# =============================================================================
# STATE SCHEMA
# =============================================================================

class AgentState(TypedDict):
    """
    The shared state that flows through the LangGraph.

    Each node reads from and writes to this dict.
    LangGraph merges partial updates — a node only needs to return
    the keys it changed, not the full state.
    """
    query:       str    # User's original question (set at entry, never changed)
    intent:      str    # Classified intent (set by intent_classifier_node)
    tool_output: str    # Raw output from the invoked tool node
    response:    str    # Final response to return to user (set by synthesize_node)
    error:       str    # Error message if a node fails (set on exception)


# =============================================================================
# GEMINI LLM (shared across nodes that need it)
# =============================================================================

def _get_llm(cfg: Config = cfg) -> ChatGoogleGenerativeAI:
    """Create a Gemini LLM instance for node-level generation."""
    return ChatGoogleGenerativeAI(
        model=cfg.GEMINI_MODEL,
        google_api_key=cfg.GOOGLE_API_KEY,
        temperature=0.4,   # Slightly higher than RAG — allows more natural phrasing
        convert_system_message_to_human=True,
        max_retries=1,   # Fail fast on 429/quota errors instead of retrying for ~30-60s
        timeout=20,
    )


# =============================================================================
# NODE 1: Intent Classifier
# =============================================================================

INTENT_SYSTEM_PROMPT = """You are an intent classifier for a Knowledge Distillation AI assistant.
Classify the user's query into EXACTLY ONE of these intents:

- "inference"  → User wants to generate financial text using the student model
- "compare"    → User wants to compare teacher vs student model outputs side by side
- "metrics"    → User wants to see evaluation metrics (perplexity, speed, compression)
- "rag"        → User wants to ask a question about finance, KD theory, or the experiment

Respond with ONLY the intent word. Nothing else. No punctuation. No explanation."""


def intent_classifier_node(state: AgentState) -> dict:
    """
    Classify the user's query to determine which action node to route to.

    Uses Gemini with a strict classification prompt to return exactly one
    of: "inference", "compare", "metrics", "rag".

    Fallback: defaults to "rag" if classification fails or returns unexpected value.
    """
    query = state["query"]
    logger.info(f"  [intent_classifier] Classifying: '{query[:60]}...'")

    try:
        llm = _get_llm(cfg)
        response = llm.invoke([
            SystemMessage(content=INTENT_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ])
        raw_intent = response.content.strip().lower().replace('"', '').replace("'", "")

        # Validate — only accept known intents
        valid_intents = {"inference", "compare", "metrics", "rag"}
        intent = raw_intent if raw_intent in valid_intents else "rag"

    except Exception as e:
        logger.warning(f"  [intent_classifier] Failed ({e}), defaulting to 'rag'")
        intent = "rag"

    logger.info(f"  [intent_classifier] Intent → '{intent}'")
    return {"intent": intent}


# =============================================================================
# NODE 2: Inference Node
# =============================================================================

def inference_node(state: AgentState) -> dict:
    """
    Run student model text generation on the user's query.

    Extracts the actual prompt from the user query (strips meta-requests
    like "generate text about" to get the core content prompt) then
    calls the generate_financial_text tool.
    """
    query = state["query"]
    logger.info(f"  [inference_node] Generating with student model...")

    try:
        # Pass the raw query as the generation prompt
        # The student model will continue from this text
        tool_result = generate_financial_text.invoke({"prompt": query})
        return {"tool_output": tool_result}
    except Exception as e:
        logger.error(f"  [inference_node] Error: {e}")
        return {"tool_output": f"Error during inference: {str(e)}", "error": str(e)}


# =============================================================================
# NODE 3: Compare Node
# =============================================================================

def compare_node(state: AgentState) -> dict:
    """
    Run the same prompt through both teacher and student models.

    Extracts the core prompt from the user's query and passes it
    to compare_teacher_student tool, which runs both models and
    returns side-by-side formatted output.
    """
    query = state["query"]
    logger.info(f"  [compare_node] Running teacher + student comparison...")

    try:
        tool_result = compare_teacher_student.invoke({"prompt": query})
        return {"tool_output": tool_result}
    except Exception as e:
        logger.error(f"  [compare_node] Error: {e}")
        return {"tool_output": f"Error during comparison: {str(e)}", "error": str(e)}


# =============================================================================
# NODE 4: RAG Node
# =============================================================================

def rag_node(state: AgentState) -> dict:
    """
    Answer the user's question using the RAG pipeline.

    Routes the full query to search_knowledge_base which retrieves
    relevant chunks from FAISS and uses Gemini to generate a grounded answer.
    """
    query = state["query"]
    logger.info(f"  [rag_node] Retrieving + generating answer...")

    try:
        tool_result = search_knowledge_base.invoke({"query": query})
        return {"tool_output": tool_result}
    except Exception as e:
        logger.error(f"  [rag_node] Error: {e}")
        return {"tool_output": f"Error during RAG retrieval: {str(e)}", "error": str(e)}


# =============================================================================
# NODE 5: Metrics Node
# =============================================================================

def metrics_node(state: AgentState) -> dict:
    """
    Return the latest evaluation metrics comparing teacher vs student.

    Reads from outputs/results.json and formats the metrics into
    a human-readable summary. No LLM call needed — pure data lookup.
    """
    logger.info(f"  [metrics_node] Fetching evaluation metrics...")

    try:
        tool_result = get_model_metrics.invoke({})
        return {"tool_output": tool_result}
    except Exception as e:
        logger.error(f"  [metrics_node] Error: {e}")
        return {"tool_output": f"Error fetching metrics: {str(e)}", "error": str(e)}


# =============================================================================
# NODE 6: Synthesize Node
# =============================================================================

SYNTHESIZE_SYSTEM_PROMPT = """You are a helpful AI assistant specializing in Knowledge Distillation 
and financial analysis. You have just performed an action to answer the user's query.

Given:
1. The user's original question
2. The raw tool output (model generation, metrics, or retrieved knowledge)

Your job is to:
- Present the information clearly and helpfully
- Add brief context if needed (e.g., explain what perplexity means if showing metrics)
- Keep formatting clean with proper sections if showing comparisons
- Be concise — don't pad with unnecessary text
- If the tool output already has a clear answer, present it without much elaboration

Do NOT add disclaimers or apologies unless something genuinely went wrong."""


def synthesize_node(state: AgentState) -> dict:
    """
    Final node: polish and format the tool output into a user-facing response.

    Takes the raw tool_output and asks Gemini to present it cleanly
    with appropriate context. This ensures consistent, well-formatted
    responses regardless of which tool was invoked.
    """
    query       = state["query"]
    tool_output = state.get("tool_output", "No output generated.")
    logger.info(f"  [synthesize_node] Synthesizing final response...")

    # If there was an error, return a clean error message without calling LLM
    if state.get("error"):
        return {
            "response": (
                f"I encountered an issue processing your request.\n"
                f"Details: {state.get('error')}\n\n"
                f"Please check that:\n"
                f"  1. The student checkpoint exists (run Phase 5 first)\n"
                f"  2. GOOGLE_API_KEY is set in your .env file\n"
                f"  3. All dependencies are installed (pip install -r requirements.txt)"
            )
        }

    try:
        llm = _get_llm(cfg)
        synthesis_prompt = (
            f"User question: {query}\n\n"
            f"Tool output:\n{tool_output}\n\n"
            f"Present this clearly to the user."
        )
        response = llm.invoke([
            SystemMessage(content=SYNTHESIZE_SYSTEM_PROMPT),
            HumanMessage(content=synthesis_prompt),
        ])
        final_response = response.content.strip()
    except Exception as e:
        # Fallback: return raw tool output if synthesis fails
        logger.warning(f"  [synthesize_node] Synthesis failed ({e}), returning raw output")
        final_response = tool_output

    return {"response": final_response}


# =============================================================================
# ROUTING FUNCTION
# =============================================================================

def route_by_intent(state: AgentState) -> str:
    """
    Conditional edge function: maps the classified intent to the next node name.

    Called by LangGraph after intent_classifier_node to determine
    which action node to route to next.

    Args:
        state: Current agent state (with "intent" populated)

    Returns:
        str: Name of the next node to execute
    """
    intent_to_node = {
        "inference": "inference_node",
        "compare":   "compare_node",
        "metrics":   "metrics_node",
        "rag":       "rag_node",
    }
    intent = state.get("intent", "rag")
    next_node = intent_to_node.get(intent, "rag_node")
    logger.info(f"  [router] intent='{intent}' → node='{next_node}'")
    return next_node
