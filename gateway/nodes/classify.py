"""
Nó de classificação: pipeline de 3 filtros em cascata.
  Filtro 1: Guards léxicos (regex + keywords, ~0ms)
  Filtro 2: kNN semântico no Qdrant (SBERT + cosine, ~22ms)
  Filtro 3: LLM fallback (Qwen 7B via Ollama, ~840ms)
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import structlog

from config import Settings
from models.schemas import ClassifyResult, OrchestratorState

logger = structlog.get_logger()
settings = Settings()

# ── Dicionário de keywords por domínio ────────────────────────────────────
DOMAIN_KEYWORDS: dict[str, set[str]] = {
    "rh": {
        "salário", "salario", "férias", "ferias", "demissão", "demissao",
        "contratação", "contratacao", "folha de pagamento", "benefício",
        "beneficio", "ponto", "horas extras", "clt", "admissão", "admissao",
        "rescisão", "rescisao", "fgts", "inss", "vale transporte", "funcionário",
        "funcionario", "colaborador", "headcount", "onboarding", "offboarding",
    },
    "financas": {
        "caixa", "receita", "despesa", "ebitda", "balanço", "balanco",
        "faturamento", "custo", "margem", "lucro", "prejuízo", "prejuizo",
        "orçamento", "orcamento", "budget", "dre", "fluxo de caixa", "p&l",
        "ativo", "passivo", "balancete", "nf", "nota fiscal", "contas a pagar",
        "contas a receber", "inadimplência", "inadimplencia",
    },
    "estoque": {
        "sku", "estoque", "inventário", "inventario", "produto", "fornecedor",
        "entrega", "lote", "validade", "armazém", "armazem", "picking",
        "reposição", "reposicao", "disponível", "disponivel", "wms",
        "entrada de mercadoria", "saída de mercadoria", "saldo de estoque",
    },
    "vendas": {
        "venda", "cliente", "pedido", "proposta", "crm", "pipeline",
        "oportunidade", "comissão", "comissao", "meta", "quota", "lead",
        "conversão", "conversao", "nps", "churn", "receita recorrente",
        "mrr", "arr", "funil", "negócio", "negocio", "contrato",
    },
}

CLASSIFY_SYSTEM_PROMPT = """Você é um classificador de domínio corporativo preciso.
Classifique a query em um ou mais dos seguintes domínios:
- financas: receita, despesa, fluxo de caixa, orçamento, DRE, contabilidade
- rh: funcionários, salários, férias, contratações, demissões, benefícios
- estoque: produtos, inventário, fornecedores, armazém, SKUs
- vendas: clientes, pedidos, CRM, metas, comissões, pipeline

Responda APENAS com JSON válido, sem texto adicional:
{"domains": ["dominio1"], "confidence": 0.95, "reasoning": "breve explicação"}

Se fora de escopo corporativo:
{"domains": [], "confidence": 1.0, "reasoning": "fora de escopo"}"""


@lru_cache(maxsize=1)
def _get_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.sbert_model_name)
    logger.info("classify.sbert_loaded", model=settings.sbert_model_name)
    return model


@lru_cache(maxsize=1)
def _get_qdrant():
    from qdrant_client import QdrantClient
    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key or None,
    )
    logger.info("classify.qdrant_connected", host=settings.qdrant_host)
    return client


class ClassifyNode:

    @staticmethod
    def warmup() -> None:
        _get_embedder()

    # ── Filtro 1: léxico ───────────────────────────────────────────────────
    @staticmethod
    def _lexical(query: str) -> list[str] | None:
        q = query.lower()
        matched = [
            domain
            for domain, keywords in DOMAIN_KEYWORDS.items()
            if any(kw in q for kw in keywords)
        ]
        if not matched:
            return None
        return matched  # pode ser multi-domínio legítimo

    # ── Filtro 2: semântico kNN ────────────────────────────────────────────
    @staticmethod
    def _semantic(query: str) -> list[str] | None:
        try:
            embedder = _get_embedder()
            qdrant = _get_qdrant()

            vector = embedder.encode(query).tolist()
            results = qdrant.search(
                collection_name=settings.qdrant_collection,
                query_vector=vector,
                limit=settings.semantic_top_k,
                score_threshold=0.80,
            )

            if not results:
                return None

            top = results[0]

            # Condição 1: threshold absoluto
            if top.score < settings.semantic_threshold:
                return None

            # Condição 2: score gap
            if len(results) > 1:
                gap = top.score - results[1].score
                if gap < settings.semantic_gap_min:
                    return None

            # Condição 3: consenso dos top-3
            top_labels = [r.payload["domain"] for r in results[:3]]
            unique = set(top_labels)

            if len(unique) == 1:
                return [top.payload["domain"]]

            # Multi-domínio com alta confiança
            if len(unique) == 2 and top.score > 0.95:
                return list(unique)

            return None  # ambíguo

        except Exception as exc:
            logger.warning("classify.semantic_error", error=str(exc))
            return None

    # ── Filtro 3: LLM fallback ─────────────────────────────────────────────
    @staticmethod
    def _llm(query: str) -> ClassifyResult:
        try:
            import ollama as ollama_client

            response = ollama_client.chat(
                model=settings.ollama_model,
                messages=[
                    {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                options={"temperature": 0.1},
            )

            raw = response["message"]["content"].strip()
            # Remove markdown fences se houver
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]

            data = json.loads(raw)
            return ClassifyResult(
                domains=data.get("domains", []),
                method="llm",
                confidence=data.get("confidence", 0.7),
                reasoning=data.get("reasoning", ""),
            )
        except Exception as exc:
            logger.error("classify.llm_error", error=str(exc))
            return ClassifyResult(
                domains=[],
                method="llm",
                confidence=0.0,
                reasoning=f"Erro no LLM: {exc}",
            )

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        query = state["query"]

        # Filtro 1
        domains = self._lexical(query)
        if domains:
            result = ClassifyResult(domains=domains, method="lexical")
            logger.info("classify.lexical_match", domains=domains)
        else:
            # Filtro 2
            domains = self._semantic(query)
            if domains:
                result = ClassifyResult(domains=domains, method="semantic")
                logger.info("classify.semantic_match", domains=domains)
            else:
                # Filtro 3
                result = self._llm(query)
                logger.info(
                    "classify.llm_match",
                    domains=result.domains,
                    confidence=result.confidence,
                )

        # SSE event: informa o frontend qual domínio foi identificado
        sse = {
            "type": "route",
            "domains": result.domains,
            "method": result.method,
        }

        return {**state, "classify_result": result, "sse_event": sse}
