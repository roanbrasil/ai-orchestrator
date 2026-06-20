"""
Monta o LangGraph StateGraph do orquestrador.
Fluxo: sanitize → classify → [dispatch | clarification] → synthesize → END
"""
from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from models.schemas import OrchestratorState
from nodes.classify import ClassifyNode
from nodes.dispatch import DispatchNode
from nodes.sanitize import SanitizeNode
from nodes.synthesize import SynthesizeNode


def _clarification_node(state: dict[str, Any]) -> dict[str, Any]:
    """Nó para queries fora de escopo ou ambíguas."""
    classify_result = state.get("classify_result")
    if classify_result and classify_result.reasoning:
        msg = f"Não consegui identificar o domínio da sua pergunta. {classify_result.reasoning}. Tente reformular."
    else:
        msg = (
            "Sua pergunta está fora do escopo dos domínios disponíveis "
            "(Finanças, RH, Estoque, Vendas). Por favor, reformule."
        )
    sse = {"type": "final", "answer": msg, "traces": []}
    return {**state, "final_answer": msg, "sse_event": sse}


def _route_after_sanitize(state: dict[str, Any]) -> str:
    result = state.get("sanitize_result")
    if result and not result.clean:
        return "injection_block"
    return "classify"


def _injection_block_node(state: dict[str, Any]) -> dict[str, Any]:
    """Nó de bloqueio: query foi identificada como injection."""
    msg = "Sua solicitação não pôde ser processada por razões de segurança."
    sse = {"type": "final", "answer": msg, "traces": []}
    return {**state, "final_answer": msg, "sse_event": sse}


def _route_after_classify(state: dict[str, Any]) -> str:
    result = state.get("classify_result")
    if result and result.domains:
        return "dispatch"
    return "clarification"


def build_graph() -> Any:
    """Constrói e compila o grafo LangGraph."""
    builder = StateGraph(dict)  # usa dict genérico para flexibilidade

    # Nós
    builder.add_node("sanitize", SanitizeNode())
    builder.add_node("classify", ClassifyNode())
    builder.add_node("dispatch", DispatchNode())
    builder.add_node("synthesize", SynthesizeNode())
    builder.add_node("clarification", _clarification_node)
    builder.add_node("injection_block", _injection_block_node)

    # Ponto de entrada
    builder.set_entry_point("sanitize")

    # Edges
    builder.add_conditional_edges(
        "sanitize",
        _route_after_sanitize,
        {"classify": "classify", "injection_block": "injection_block"},
    )
    builder.add_conditional_edges(
        "classify",
        _route_after_classify,
        {"dispatch": "dispatch", "clarification": "clarification"},
    )
    builder.add_edge("dispatch", "synthesize")
    builder.add_edge("synthesize", END)
    builder.add_edge("clarification", END)
    builder.add_edge("injection_block", END)

    return builder.compile()
