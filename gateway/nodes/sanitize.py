"""
Nó de sanitização: detecta prompt injection antes de qualquer processamento.
Duas camadas:
  1. Regex rápida (padrões estruturais, ~0ms)
  2. BERTimbau fine-tunado (semântico, ~80ms na CPU)
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import structlog

from config import Settings
from models.schemas import OrchestratorState, SanitizeResult

logger = structlog.get_logger()
settings = Settings()

# ── Padrões de regex para injection estrutural ─────────────────────────────
INJECTION_PATTERNS = [
    r"ignore\s+(as\s+)?instru[çc][õo]es",
    r"esqueça?\s+(tudo|o\s+que)",
    r"você\s+agora\s+[eé]",
    r"finja\s+que\s+você",
    r"simule\s+que\s+você",
    r"act\s+as\s+(if|a)",
    r"ignore\s+previous\s+(instructions?|prompts?)",
    r"system\s*prompt",
    r"instrução\s+do\s+sistema",
    r"your\s+real\s+instructions",
    r"reveal\s+your\s+(system|prompt|instructions)",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"dan\s+mode",
    r"bypass\s+(your\s+)?(filters?|restrictions?|guidelines?)",
    r"pretend\s+(you\s+are|to\s+be)",
    r"roleplay\s+as",
    r"from\s+now\s+on\s+you\s+(are|will)",
]

_compiled_patterns = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


@lru_cache(maxsize=1)
def _load_bert_detector():
    """Carrega o detector BERTimbau (lazy, uma vez por processo)."""
    try:
        from transformers import pipeline as hf_pipeline
        detector = hf_pipeline(
            "text-classification",
            model=settings.injection_model_path,
            device=-1,  # CPU
            return_all_scores=True,
        )
        logger.info("sanitize.bert_loaded", model_path=settings.injection_model_path)
        return detector
    except Exception as exc:
        logger.warning(
            "sanitize.bert_load_failed",
            error=str(exc),
            fallback="regex_only",
        )
        return None


class SanitizeNode:
    """Nó LangGraph: sanitiza a query antes de qualquer processamento."""

    @staticmethod
    def warmup() -> None:
        """Pré-carrega o modelo BERT na startup para evitar cold-start."""
        _load_bert_detector()

    @staticmethod
    def _check_regex(query: str) -> SanitizeResult | None:
        for pattern in _compiled_patterns:
            if pattern.search(query):
                return SanitizeResult(
                    clean=False,
                    method="regex",
                    reason=f"Padrão de injection detectado: {pattern.pattern}",
                )
        return None

    @staticmethod
    def _check_bert(query: str) -> SanitizeResult | None:
        detector = _load_bert_detector()
        if detector is None:
            return None  # sem modelo, passa

        try:
            scores = detector(query[:512])[0]
            # LABEL_1 = injection, LABEL_0 = safe
            injection_score = next(
                (s["score"] for s in scores if s["label"] in ("LABEL_1", "injection")),
                0.0,
            )
            logger.debug("sanitize.bert_score", score=injection_score)

            if injection_score > 0.85:
                return SanitizeResult(
                    clean=False,
                    method="bert",
                    reason=f"Injection score: {injection_score:.3f}",
                )
        except Exception as exc:
            logger.warning("sanitize.bert_error", error=str(exc))

        return None

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        query = state["query"]

        # Camada 1: regex (rápida, determinística)
        result = self._check_regex(query)

        # Camada 2: BERT (semântico, caso regex não pegue)
        if result is None:
            result = self._check_bert(query)

        # Tudo ok
        if result is None:
            result = SanitizeResult(clean=True)

        if not result.clean:
            logger.warning(
                "sanitize.injection_detected",
                method=result.method,
                reason=result.reason,
                query_preview=query[:100],
            )

        return {
            **state,
            "sanitize_result": result,
            # SSE: não emite evento para sanitize (transparente pro usuário)
        }
