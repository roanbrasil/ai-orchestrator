"""
AI-Orchestrator — Gateway principal
FastAPI + LangGraph multi-agent gateway com roteamento semântico,
detecção de injection e fan-out paralelo.
"""
from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import Settings
from models.schemas import ChatRequest, ChatResponse, HealthResponse
from nodes.classify import ClassifyNode
from nodes.dispatch import DispatchNode
from nodes.sanitize import SanitizeNode
from nodes.synthesize import SynthesizeNode
from orchestrator import build_graph

logger = structlog.get_logger()
settings = Settings()
security = HTTPBearer()

# Rate limiter simples em memória (single-instance)
_request_counts: dict[str, list[float]] = defaultdict(list)
RATE_LIMIT_REQUESTS = 60
RATE_LIMIT_WINDOW_SECONDS = 3600


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicializa recursos na startup."""
    logger.info("gateway.startup", version="1.0.0")
    # Pré-carrega modelos pesados para evitar cold-start na 1a request
    SanitizeNode.warmup()
    ClassifyNode.warmup()
    logger.info("gateway.ready")
    yield
    logger.info("gateway.shutdown")


app = FastAPI(
    title="AI-Orchestrator Gateway",
    description="Multi-agent gateway com roteamento semântico on-premise",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Dependências de segurança ──────────────────────────────────────────────

def check_rate_limit(request: Request) -> None:
    ip = request.client.host
    now = time.time()
    _request_counts[ip] = [
        t for t in _request_counts[ip]
        if now - t < RATE_LIMIT_WINDOW_SECONDS
    ]
    if len(_request_counts[ip]) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail="Rate limit excedido. Tente novamente em 1 hora.",
        )
    _request_counts[ip].append(now)


def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> None:
    if credentials.credentials != settings.access_token:
        raise HTTPException(status_code=401, detail="Token inválido")


# ── Rotas ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["infra"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version="1.0.0")


@app.post(
    "/chat",
    tags=["chat"],
    dependencies=[Depends(check_rate_limit), Depends(verify_token)],
)
async def chat(body: ChatRequest) -> StreamingResponse:
    """
    Endpoint principal — retorna SSE com 3 tipos de evento:
      - {"type": "route",  "domains": [...], "method": "..."}
      - {"type": "agent",  "domain": "...",  "status": "done|timeout|error"}
      - {"type": "final",  "answer": "...",  "traces": [...]}
    """
    graph = build_graph()

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            async for event in graph.astream_events(
                {"query": body.query, "session_id": body.session_id},
                version="v1",
            ):
                if event["event"] == "on_chain_stream":
                    data = event.get("data", {}).get("chunk", {})
                    if "sse_event" in data:
                        yield f"data: {json.dumps(data['sse_event'])}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.error("gateway.stream_error", error=str(exc))
            yield f"data: {json.dumps({'type': 'error', 'message': 'Erro interno'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
