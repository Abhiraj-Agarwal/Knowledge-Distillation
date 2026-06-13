# =============================================================================
# agents/graph.py
# =============================================================================
# FILE OVERVIEW:
#   Defines and compiles the LangGraph StateGraph — the multi-step reasoning
#   agent that intelligently routes user queries to the right action.
#
# WHAT IS LANGGRAPH?
#   LangGraph is a library for building stateful, multi-step LLM applications
#   as directed graphs. Unlike a simple LLM call, a graph can:
#     - Maintain state across multiple steps
#     - Branch based on conditions (e.g., user intent)
#     - Loop until a condition is met
#     - Recover from errors gracefully
#
# GRAPH STRUCTURE:
#
#   START
#     ↓
#   [intent_classifier_node]  ← Gemini classifies intent from query
#     ↓ (conditional edge — routes based on intent)
#     ├─→ [inference_node]   (intent = "inference")
#     ├─→ [compare_node]     (intent = "compare")
#     ├─→ [metrics_node]     (intent = "metrics")
#     └─→ [rag_node]         (intent = "rag")
#                 ↓ (all paths merge here)
#           [synthesize_node]  ← Gemini formats final response
#                 ↓
#               END
#
# USAGE:
#   from agents.graph import build_agent, run_agent
#
#   agent = build_agent(cfg)
#   result = run_agent(agent, "What is the student model's perplexity?")
#   print(result["response"])
#
# STANDALONE DEMO:
#   python agents/graph.py
# =============================================================================

from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from core.config   import Config, cfg
from core.utils    import get_logger
from agents.nodes  import (
    AgentState,
    intent_classifier_node,
    inference_node,
    compare_node,
    rag_node,
    metrics_node,
    synthesize_node,
    route_by_intent,
)

logger = get_logger("agent_graph")


# =============================================================================
# GRAPH BUILDER
# =============================================================================

def build_agent(cfg: Config = cfg):
    """
    Build and compile the LangGraph StateGraph agent.

    Registers all nodes and edges, then compiles into a runnable
    CompiledGraph object that accepts {"query": "..."} and returns
    the full agent state including {"response": "..."}.

    Compilation validates the graph structure (no orphan nodes,
    all conditional edges have valid targets, etc.).

    Args:
        cfg: Project configuration (needed for LLM settings)

    Returns:
        CompiledGraph: Compiled LangGraph ready to invoke
    """
    logger.info("  Building LangGraph agent...")

    # ── Create the state graph with our AgentState schema ─────────────────────
    # StateGraph(AgentState) ensures all nodes receive and return AgentState-
    # compatible dicts. LangGraph validates types at compile time.
    graph = StateGraph(AgentState)

    # ── Register nodes ────────────────────────────────────────────────────────
    # Each node is a Python function (defined in agents/nodes.py)
    # Node names are strings used to reference them in edges.
    graph.add_node("intent_classifier_node", intent_classifier_node)
    graph.add_node("inference_node",         inference_node)
    graph.add_node("compare_node",           compare_node)
    graph.add_node("rag_node",               rag_node)
    graph.add_node("metrics_node",           metrics_node)
    graph.add_node("synthesize_node",        synthesize_node)

    # ── Define edges ──────────────────────────────────────────────────────────
    # Entry edge: START → intent_classifier_node (always first step)
    graph.add_edge(START, "intent_classifier_node")

    # Conditional edge: intent_classifier_node → one of 4 action nodes
    # route_by_intent() reads state["intent"] and returns the next node name
    graph.add_conditional_edges(
        "intent_classifier_node",   # From this node...
        route_by_intent,            # ...call this function to decide where to go
        {                           # Mapping: function return value → node name
            "inference_node": "inference_node",
            "compare_node":   "compare_node",
            "rag_node":       "rag_node",
            "metrics_node":   "metrics_node",
        },
    )

    # All action nodes converge to synthesize_node
    for action_node in ["inference_node", "compare_node", "rag_node", "metrics_node"]:
        graph.add_edge(action_node, "synthesize_node")

    # Final edge: synthesize_node → END
    graph.add_edge("synthesize_node", END)

    # ── Compile the graph ─────────────────────────────────────────────────────
    # Compilation validates structure and creates the executable graph.
    compiled_graph = graph.compile()

    logger.info("  ✅ LangGraph agent compiled successfully.")
    logger.info("     Nodes: intent_classifier → [inference|compare|rag|metrics] → synthesize")

    return compiled_graph


# =============================================================================
# QUERY INTERFACE
# =============================================================================

def run_agent(agent, query: str, verbose: bool = True) -> dict:
    """
    Run the compiled LangGraph agent on a user query.

    Invokes the graph with the initial state {"query": query} and all
    other fields as empty strings. The graph fills in intent, tool_output,
    and response as it progresses through the nodes.

    Args:
        agent:   Compiled LangGraph (from build_agent())
        query:   User's natural language question
        verbose: If True, print each step as the graph executes

    Returns:
        dict: Final agent state including:
            - "query":       Original question
            - "intent":      Classified intent
            - "tool_output": Raw tool result
            - "response":    Final formatted answer for the user
    """
    if verbose:
        print(f"\n{'═' * 60}")
        print(f"Agent Query: {query}")
        print(f"{'═' * 60}")

    # Initial state — query is set, everything else starts empty
    initial_state: AgentState = {
        "query":       query,
        "intent":      "",
        "tool_output": "",
        "response":    "",
        "error":       "",
    }

    # stream() yields (node_name, partial_state_update) for each step
    # This lets us observe the graph executing in real-time
    final_state = initial_state.copy()
    for step_output in agent.stream(initial_state):
        for node_name, partial_state in step_output.items():
            if verbose:
                print(f"\n  ▶ Node: {node_name}")
                # Show meaningful partial state updates
                for key, val in partial_state.items():
                    if val and key != "query":
                        preview = str(val)[:100].replace("\n", " ")
                        print(f"    {key}: {preview}{'...' if len(str(val)) > 100 else ''}")
            # Merge partial state into final_state
            final_state.update(partial_state)

    if verbose:
        print(f"\n{'─' * 60}")
        print(f"Final Response:\n{final_state.get('response', 'No response generated.')}")
        print(f"{'═' * 60}")

    return final_state


# =============================================================================
# STANDALONE DEMO
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("LangGraph Agent — Interactive Demo")
    print("=" * 60)
    print("Building agent...")

    agent = build_agent(cfg)

    # Demo queries that exercise all four routing paths
    demo_queries = [
        # Triggers: metrics_node
        "What are the perplexity scores and speedup numbers from the evaluation?",
        # Triggers: rag_node
        "How does temperature scaling work in knowledge distillation?",
        # Triggers: inference_node
        "Generate a financial analysis about portfolio diversification.",
        # Triggers: compare_node
        "Compare the teacher and student outputs for: What is a mutual fund?",
    ]

    for i, query in enumerate(demo_queries, 1):
        print(f"\n{'─' * 60}")
        print(f"Demo Query {i}: {query}")
        result = run_agent(agent, query, verbose=True)

    print("\n" + "=" * 60)
    print("✅ LangGraph agent demo complete.")
