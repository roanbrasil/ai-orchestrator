"""
Nó de dispatch: fan-out paralelo para os agentes de domínio.
- ThreadPoolExecutor para paralelismo no wall clock
- Deadline individual por agente
- Resultado parcial marcado, não descartado
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from typing import Any

import structlog

from config import Settings
from models.schemas import AgentResult
from nodes.agents import run_agent

logger = structlog.get_logger()
settings = Settings()


class DispatchNode:

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        classify_result = state["classify_result"]
        domains = classify_result.domains
        query = state["query"]
        session_id = state["session_id"]

        if not domains:
            return {
                **state,
                "agent_results": {},
                "sse_event": {
                    "type": "agent",
                    "domain": "none",
                    "status": "clarification",
                },
            }

        results: dict[str, AgentResult] = {}
        sse_events = []

        with ThreadPoolExecutor(max_workers=len(domains)) as executor:
            futures = {
                executor.submit(run_agent, domain, query, session_id): domain
                for domain in domains
            }

            for future in as_completed(
                futures, timeout=settings.agent_deadline_seconds + 2
            ):
                domain = futures[future]
                t0 = time.monotonic()

                try:
                    agent_output = future.result(
                        timeout=settings.agent_deadline_seconds
                    )
                    results[domain] = AgentResult(
                        domain=domain,
                        status="done",
                        partial=False,
                        answer=agent_output["answer"],
                        traces=agent_output.get("traces", []),
                        elapsed_ms=(time.monotonic() - t0) * 1000,
                    )
                    logger.info(
                        "dispatch.agent_done",
                        domain=domain,
                        elapsed_ms=results[domain].elapsed_ms,
                    )

                except TimeoutError:
                    results[domain] = AgentResult(
                        domain=domain,
                        status="timeout",
                        partial=True,
                        elapsed_ms=settings.agent_deadline_seconds * 1000,
                    )
                    logger.warning("dispatch.agent_timeout", domain=domain)

                except Exception as exc:
                    results[domain] = AgentResult(
                        domain=domain,
                        status="error",
                        partial=True,
                        traces=[{"error": str(exc)}],
                        elapsed_ms=(time.monotonic() - t0) * 1000,
                    )
                    logger.error("dispatch.agent_error", domain=domain, error=str(exc))

                sse_events.append({
                    "type": "agent",
                    "domain": domain,
                    "status": results[domain].status,
                    "elapsed_ms": results[domain].elapsed_ms,
                })

        # Emite o último evento SSE (o gateway vai pegar via stream)
        last_sse = sse_events[-1] if sse_events else None

        return {**state, "agent_results": results, "sse_event": last_sse}
