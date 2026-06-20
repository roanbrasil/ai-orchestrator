"""
Agentes ReAct por domínio.
Cada agente tem:
  - tools escopadas (só do seu domínio)
  - system prompt especializado
  - limite de iterações (MAX_TOOL_ITERATIONS)
  - deadline no wall clock (gerenciado pelo dispatcher)
"""
from __future__ import annotations

import os
from typing import Any

import httpx
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()

INTERNAL_KEY = os.environ.get("INTERNAL_SERVICE_KEY", "")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen:7b-instruct-q4_K_M")

SERVICE_URLS = {
    "financas": os.environ.get("FINANCAS_SERVICE_URL", "http://localhost:8101"),
    "rh": os.environ.get("RH_SERVICE_URL", "http://localhost:8102"),
    "estoque": os.environ.get("ESTOQUE_SERVICE_URL", "http://localhost:8103"),
    "vendas": os.environ.get("VENDAS_SERVICE_URL", "http://localhost:8104"),
}

MAX_TOOL_ITERATIONS = int(os.environ.get("MAX_TOOL_ITERATIONS", "6"))

_HEADERS = {"X-Internal-Key": INTERNAL_KEY, "Content-Type": "application/json"}


def _call_service(domain: str, path: str, params: dict | None = None) -> dict:
    """Helper para chamadas HTTP aos microsserviços."""
    url = f"{SERVICE_URLS[domain]}{path}"
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(url, headers=_HEADERS, params=params or {})
        resp.raise_for_status()
        return resp.json()


# ── Tools de Finanças ──────────────────────────────────────────────────────
@tool
def get_revenue_report(period: str = "current_month") -> dict:
    """Retorna relatório de receita. period: current_month, last_month, current_quarter, ytd"""
    return _call_service("financas", "/revenue", {"period": period})


@tool
def get_expense_summary(period: str = "current_month", category: str = "") -> dict:
    """Retorna resumo de despesas por período e categoria opcional."""
    return _call_service("financas", "/expenses", {"period": period, "category": category})


@tool
def get_cash_flow(period: str = "current_month") -> dict:
    """Retorna fluxo de caixa do período."""
    return _call_service("financas", "/cash-flow", {"period": period})


@tool
def get_budget_vs_actual(department: str = "") -> dict:
    """Compara orçado vs realizado. department: nome do departamento ou vazio para todos."""
    return _call_service("financas", "/budget-vs-actual", {"department": department})


# ── Tools de RH ────────────────────────────────────────────────────────────
@tool
def get_employee_info(employee_name: str) -> dict:
    """Retorna informações de um funcionário pelo nome."""
    return _call_service("rh", "/employees/search", {"name": employee_name})


@tool
def get_vacation_balance(employee_name: str) -> dict:
    """Retorna saldo de férias de um funcionário."""
    return _call_service("rh", "/employees/vacation", {"name": employee_name})


@tool
def get_payroll_summary(period: str = "current_month", department: str = "") -> dict:
    """Retorna resumo da folha de pagamento."""
    return _call_service("rh", "/payroll", {"period": period, "department": department})


@tool
def get_department_headcount(department: str = "") -> dict:
    """Retorna headcount por departamento."""
    return _call_service("rh", "/headcount", {"department": department})


# ── Tools de Estoque ───────────────────────────────────────────────────────
@tool
def get_stock_level(sku: str = "", product_name: str = "") -> dict:
    """Retorna nível de estoque por SKU ou nome do produto."""
    return _call_service("estoque", "/stock", {"sku": sku, "name": product_name})


@tool
def get_low_stock_alerts(threshold: int = 10) -> dict:
    """Lista produtos com estoque abaixo do threshold."""
    return _call_service("estoque", "/alerts/low-stock", {"threshold": threshold})


@tool
def get_supplier_info(supplier_name: str) -> dict:
    """Retorna informações de um fornecedor."""
    return _call_service("estoque", "/suppliers/search", {"name": supplier_name})


# ── Tools de Vendas ────────────────────────────────────────────────────────
@tool
def get_sales_report(period: str = "current_month", seller: str = "") -> dict:
    """Retorna relatório de vendas por período e vendedor opcional."""
    return _call_service("vendas", "/sales", {"period": period, "seller": seller})


@tool
def get_commission_report(seller_name: str, period: str = "current_month") -> dict:
    """Retorna relatório de comissões de um vendedor."""
    return _call_service("vendas", "/commissions", {"seller": seller_name, "period": period})


@tool
def get_pipeline_status(stage: str = "") -> dict:
    """Retorna status do pipeline de vendas por estágio."""
    return _call_service("vendas", "/pipeline", {"stage": stage})


# ── Mapeamento domínio → tools + prompt ───────────────────────────────────
DOMAIN_CONFIG: dict[str, dict] = {
    "financas": {
        "tools": [get_revenue_report, get_expense_summary, get_cash_flow, get_budget_vs_actual],
        "system_prompt": (
            "Você é o agente de Finanças. Responda perguntas sobre receita, despesa, "
            "fluxo de caixa e orçamento. Use as ferramentas disponíveis para buscar dados reais. "
            "Seja preciso com números e períodos. Não invente valores. "
            "Se não encontrar o dado, diga claramente."
        ),
    },
    "rh": {
        "tools": [get_employee_info, get_vacation_balance, get_payroll_summary, get_department_headcount],
        "system_prompt": (
            "Você é o agente de Recursos Humanos. Responda perguntas sobre funcionários, "
            "salários, férias e headcount. Use as ferramentas para buscar dados reais. "
            "Proteja dados pessoais sensíveis — retorne apenas o necessário para responder. "
            "Não invente dados sobre funcionários."
        ),
    },
    "estoque": {
        "tools": [get_stock_level, get_low_stock_alerts, get_supplier_info],
        "system_prompt": (
            "Você é o agente de Estoque. Responda perguntas sobre níveis de estoque, "
            "produtos e fornecedores. Use as ferramentas para buscar dados reais. "
            "Informe claramente quando um produto está com estoque crítico."
        ),
    },
    "vendas": {
        "tools": [get_sales_report, get_commission_report, get_pipeline_status],
        "system_prompt": (
            "Você é o agente de Vendas. Responda perguntas sobre vendas, comissões e pipeline. "
            "Use as ferramentas para buscar dados reais. "
            "Seja preciso com metas e valores. Não invente métricas."
        ),
    },
}


def run_agent(domain: str, query: str, session_id: str) -> dict[str, Any]:
    """
    Executa o agente ReAct para o domínio especificado.
    Retorna {"answer": str, "traces": list}.
    """
    from langchain_community.chat_models import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage
    from langgraph.prebuilt import create_react_agent

    config = DOMAIN_CONFIG.get(domain)
    if not config:
        return {"answer": f"Domínio '{domain}' não reconhecido.", "traces": []}

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
    )

    # Cria agente ReAct com limite de iterações
    agent = create_react_agent(
        model=llm,
        tools=config["tools"],
        # recursion_limit controla o máximo de iterações do loop ReAct
        # cada "volta" = 1 LLM call + 1 tool call
        state_modifier=SystemMessage(content=config["system_prompt"]),
    )

    messages = [HumanMessage(content=query)]
    traces = []
    answer = ""

    try:
        result = agent.invoke(
            {"messages": messages},
            config={"recursion_limit": MAX_TOOL_ITERATIONS * 2},  # *2: agent + tool nodes
        )

        # Extrai a resposta final (última mensagem AI)
        for msg in reversed(result["messages"]):
            if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
                answer = msg.content
                break

        # Coleta traces das tool calls
        for msg in result["messages"]:
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    traces.append({
                        "tool": tc["name"],
                        "args": tc["args"],
                    })

    except Exception as exc:
        logger.error("agent.error", domain=domain, error=str(exc))
        answer = f"Erro ao processar resposta do agente de {domain}."

    return {"answer": answer, "traces": traces}
