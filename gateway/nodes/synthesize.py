"""
Nó de síntese: combina respostas de múltiplos agentes.
  - 1 domínio sem erro   → passthrough
  - N domínios completos → síntese via LLM
  - Parcial (timeout)    → síntese + aviso explícito
"""
from __future__ import annotations

from typing import Any

import structlog

from config import Settings
from models.schemas import AgentResult

logger = structlog.get_logger()
settings = Settings()

SYNTHESIZE_PROMPT = """Você recebeu respostas de múltiplos especialistas corporativos.
Sintetize as informações em uma resposta coesa, clara e completa.
Não repita os mesmos dados, integre as informações.
Se houver números de domínios diferentes que se relacionam, conecte-os.
Seja objetivo e preciso."""


class SynthesizeNode:

    @staticmethod
    def _llm_synthesize(results: dict[str, AgentResult], query: str) -> str:
        try:
            import ollama as ollama_client

            context_parts = []
            for domain, result in results.items():
                if not result.partial and result.answer:
                    context_parts.append(f"[{domain.upper()}]\n{result.answer}")

            context = "\n\n".join(context_parts)
            user_msg = f"Pergunta original: {query}\n\nRespostas dos especialistas:\n{context}"

            response = ollama_client.chat(
                model=settings.ollama_model,
                messages=[
                    {"role": "system", "content": SYNTHESIZE_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                options={"temperature": 0.3},
            )
            return response["message"]["content"]
        except Exception as exc:
            logger.error("synthesize.llm_error", error=str(exc))
            # Fallback: concatena as respostas
            parts = [
                f"**{d.upper()}**: {r.answer}"
                for d, r in results.items()
                if not r.partial and r.answer
            ]
            return "\n\n".join(parts)

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        results: dict[str, AgentResult] = state["agent_results"]
        query = state["query"]

        if not results:
            final = "Não foi possível identificar o domínio da sua pergunta. Tente reformular."
            return {
                **state,
                "final_answer": final,
                "sse_event": {"type": "final", "answer": final, "traces": []},
            }

        completed = {d: r for d, r in results.items() if not r.partial}
        partial = {d: r for d, r in results.items() if r.partial}

        # Caso 1: domínio único completo
        if len(results) == 1 and not partial:
            only = list(completed.values())[0]
            answer = only.answer or "Sem resposta do agente."

        # Caso 2: multi-domínio, todos completos
        elif not partial:
            answer = self._llm_synthesize(completed, query)

        # Caso 3: parcial (algum timeout/erro)
        else:
            if completed:
                base = self._llm_synthesize(completed, query)
            else:
                base = "Não foi possível obter dados no momento."

            domains_failed = list(partial.keys())
            reasons = [
                f"{d} ({r.status})" for d, r in partial.items()
            ]
            aviso = (
                f"\n\n⚠️ **Informações incompletas**: os domínios "
                f"{', '.join(reasons)} não responderam a tempo. "
                f"Tente novamente para uma resposta completa."
            )
            answer = base + aviso

        # Coleta todas as traces
        all_traces = []
        for domain, result in results.items():
            for trace in result.traces:
                all_traces.append({"domain": domain, **trace})

        logger.info(
            "synthesize.done",
            domains_completed=list(completed.keys()),
            domains_partial=list(partial.keys()),
        )

        sse = {"type": "final", "answer": answer, "traces": all_traces}

        return {**state, "final_answer": answer, "traces": all_traces, "sse_event": sse}
