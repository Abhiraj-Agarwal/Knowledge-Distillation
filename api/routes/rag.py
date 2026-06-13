# =============================================================================
# api/routes/rag.py
# =============================================================================
# FILE OVERVIEW:
#   FastAPI routes for RAG-powered Q&A and the LangGraph agent.
#
# ENDPOINTS:
#   POST /ask
#     → RAG pipeline: retrieve relevant docs + Gemini answer
#     → Returns grounded answer + source documents
#
#   POST /agent
#     → LangGraph multi-step agent
#     → Classifies intent, routes to right tool, synthesizes response
#     → Handles: inference, compare, metrics, and RAG queries
#
# EXAMPLE REQUESTS:
#   curl -X POST http://localhost:8000/ask \
#     -H "Content-Type: application/json" \
#     -d '{"question": "What is the student model perplexity?"}'
#
#   curl -X POST http://localhost:8000/agent \
#     -H "Content-Type: application/json" \
#     -d '{"query": "Compare teacher and student on describing ETFs"}'
# =============================================================================

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Depends, Request

from api.schemas import (
    AskRequest, AskResponse, SourceDocument,
    AgentRequest, AgentResponse,
)

router = APIRouter(prefix="", tags=["RAG & Agent"])


def get_registry(request: Request) -> dict:
    """FastAPI dependency: extract registry from app state."""
    return request.app.state.registry


# =============================================================================
# POST /ask — RAG-powered Q&A
# =============================================================================

@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask the Finance + KD knowledge base",
    description=(
        "Ask any question about finance, knowledge distillation, or the experiment "
        "results. Uses RAG (FAISS + Gemini) to retrieve relevant context and generate "
        "a grounded, accurate answer. Sources are returned for transparency."
    ),
)
async def ask_endpoint(
    body: AskRequest,
    registry: dict = Depends(get_registry),
) -> AskResponse:
    """
    Retrieval-Augmented Generation endpoint.

    Embeds the question, searches the FAISS index for relevant chunks,
    and passes them to Gemini with a grounding prompt.
    """
    rag_chain = registry.get("rag_chain")

    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "RAG chain not available. "
                "Check that GOOGLE_API_KEY is set and the knowledge base is built."
            ),
        )

    try:
        from rag.rag_pipeline import ask_rag
        result = ask_rag(rag_chain, body.question)

        # Construct source documents list
        sources = []
        if body.include_sources:
            for src in result.get("sources", []):
                sources.append(SourceDocument(
                    source=src.get("source", "unknown"),
                    topic=src.get("topic", "unknown"),
                    content_preview=src.get("content_preview", ""),
                ))

        return AskResponse(
            question=body.question,
            answer=result["answer"],
            sources=sources,
            num_sources=result["num_sources"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {str(e)}")


# =============================================================================
# POST /agent — LangGraph agent
# =============================================================================

@router.post(
    "/agent",
    response_model=AgentResponse,
    summary="LangGraph multi-step reasoning agent",
    description=(
        "The intelligent agent auto-classifies your query and routes it to the "
        "best tool: model inference, teacher/student comparison, metrics lookup, "
        "or RAG knowledge retrieval. "
        "Returns both the classified intent and the synthesized final response."
    ),
)
async def agent_endpoint(
    body: AgentRequest,
    registry: dict = Depends(get_registry),
) -> AgentResponse:
    """
    LangGraph StateGraph agent endpoint.

    Processes the query through: intent classification → action node → synthesis.
    """
    agent = registry.get("agent")

    if agent is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "LangGraph agent not available. "
                "Check that GOOGLE_API_KEY is set and all models are loaded."
            ),
        )

    try:
        from agents.graph import run_agent
        result = run_agent(agent, body.query, verbose=False)

        return AgentResponse(
            query=body.query,
            intent=result.get("intent", "unknown"),
            response=result.get("response", "No response generated."),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent query failed: {str(e)}")
