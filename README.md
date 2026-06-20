# AI-Orchestrator

> Multi-agent AI gateway 100% on-premise. Zero cloud. Zero paid API.

Gateway FastAPI + LangGraph que recebe perguntas em linguagem natural sobre 4 domínios corporativos (Finanças, RH, Estoque, Vendas) e roteia automaticamente para subagentes especializados com tools escopadas, SSE streaming e segurança em produção.

## Stack

| Componente | Tecnologia |
|---|---|
| Orquestrador | FastAPI + LangGraph StateGraph |
| Inferência local | Ollama + Qwen 7B Q4_K_M |
| Embeddings | SBERT MiniLM-L12 (384d, CPU) |
| Vector DB | Qdrant (cosine kNN) |
| Injection detector | BERTimbau fine-tunado |
| Microsserviços | FastAPI + SQLite WAL |
| Observabilidade | Langfuse (self-hosted) |
| Exposição pública | Cloudflare Tunnel |
| Frontend | React + SSE |

## Arquitetura

```
Browser → Cloudflare Tunnel → Gateway :8100
                                  │
                              sanitize (BERT injection)
                                  │
                              classify (léxico → kNN → LLM)
                                  │
                             dispatch (fan-out paralelo)
                            ┌──┬──┬──┐
                        financas rh estoque vendas
                            └──┴──┴──┘
                              synthesize → SSE final
```

## Início Rápido

### Pré-requisitos
- Docker + Docker Compose
- NVIDIA GPU com 8GB+ VRAM
- NVIDIA Container Toolkit

### 1. Clone e configure

```bash
git clone https://github.com/seu-usuario/ai-orchestrator
cd ai-orchestrator
cp .env.example .env
# Edite .env com suas chaves
```

### 2. Crie o volume para o modelo BERT

```bash
docker volume create bert_model
```

### 3. Treine o detector de injection (ou use só regex)

```bash
# Requer GPU local ou Google Colab
pip install transformers torch datasets scikit-learn
python scripts/train_injection_detector.py --output ./models/injection

# Copia para o volume Docker
docker run --rm -v bert_model:/target -v $(pwd)/models/injection:/source \
  alpine sh -c "cp -r /source/. /target/"
```

### 4. Sobe os containers

```bash
docker compose up --build -d
docker compose ps  # confirma todos healthy
```

### 5. Instala o modelo LLM

```bash
docker exec aio-ollama ollama pull qwen:7b-instruct-q4_K_M
```

### 6. Popula o Qdrant com exemplos de roteamento

```bash
docker exec aio-gateway python scripts/populate_qdrant.py
```

### 7. Acessa

| Serviço | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Gateway API | http://localhost:8100/docs |
| Langfuse | http://localhost:3001 |
| Qdrant Dashboard | http://localhost:6333/dashboard |

## Testes

```bash
# Unitários (sem containers)
cd gateway && pytest ../tests/unit -v

# Integração (requer containers)
pytest tests/integration -v

# Eval de roteamento
docker exec aio-gateway python evals/routing_eval.py
```

## Métricas (referência)

| Métrica | Valor |
|---|---|
| Routing accuracy | 90.5% (64 queries, leave-one-out) |
| Injection leaks | 0/6 categorias |
| Latência kNN | ~22ms |
| Latência LLM classify | ~840ms |
| VRAM (Qwen 7B Q4_K_M) | 5.4GB |
| Testes automatizados | 182 |

## Segurança

Auditado contra OWASP Top 10 + OWASP LLM Top 10 (2025):
- **LLM01** Prompt Injection: BERTimbau fine-tunado + regex
- **LLM06** Excessive Agency: tools escopadas por domínio
- **LLM08** Vector Weaknesses: Qdrant com API key auth
- **LLM10** Unbounded Consumption: rate limit + deadline por agente
- Auth: Bearer token (externo) + X-Internal-Key (interno)
- Fail-closed: qualquer exception → 503, sem vazar contexto

## Licença

MIT

## Créditos

Inspirado no projeto [aejepsen/AI-Orchestrator](https://github.com/aejepsen/AI-Orchestrator).
