from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Auth
    access_token: str
    internal_service_key: str

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str = ""
    qdrant_collection: str = "routing_examples"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen:7b-instruct-q4_K_M"

    # Modelos locais
    injection_model_path: str = "./models/injection"
    sbert_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Langfuse
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3001"

    # Microsserviços
    financas_service_url: str = "http://localhost:8101"
    rh_service_url: str = "http://localhost:8102"
    estoque_service_url: str = "http://localhost:8103"
    vendas_service_url: str = "http://localhost:8104"

    # Parâmetros do orquestrador
    agent_deadline_seconds: float = 30.0
    max_tool_iterations: int = 6
    semantic_threshold: float = 0.92
    semantic_gap_min: float = 0.05
    semantic_top_k: int = 5
