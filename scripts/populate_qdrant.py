#!/usr/bin/env python3
"""
Popula o Qdrant com exemplos de roteamento por domínio.
Execute uma vez após subir os containers:
  docker exec aio-gateway python scripts/populate_qdrant.py
"""
import os, uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "routing_examples")
SBERT_MODEL = os.environ.get("SBERT_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

ROUTING_EXAMPLES = {
    "financas": [
        "qual foi o faturamento do mês passado?",
        "como está o fluxo de caixa desta semana?",
        "qual é a margem bruta atual?",
        "me mostra o DRE do trimestre",
        "quais são as despesas com infraestrutura?",
        "temos orçamento disponível para contratar?",
        "qual o total de contas a pagar?",
        "quanto foi a receita no Q3?",
        "como está a inadimplência?",
        "qual o EBITDA do semestre?",
        "preciso do balancete de março",
        "qual é o resultado operacional do mês?",
        "me mostra o budget versus realizado",
        "qual foi o custo total da empresa no mês?",
        "quanto temos de caixa disponível?",
    ],
    "rh": [
        "qual é o salário médio da equipe de TI?",
        "quantos dias de férias a Ana tem disponível?",
        "quero ver a folha de pagamento do mês",
        "quantos funcionários temos no total?",
        "qual é o headcount do departamento de vendas?",
        "quando é o prazo para bater o ponto?",
        "qual é o processo de demissão?",
        "como faço para solicitar férias?",
        "me mostra os funcionários em férias agora",
        "qual é o plano de benefícios?",
        "temos vagas abertas em TI?",
        "qual foi a última contratação?",
        "quando vence o contrato de experiência do Pedro?",
        "qual é a política de home office?",
        "me mostra o organograma do time",
    ],
    "estoque": [
        "qual é o nível de estoque do SKU-001?",
        "quais produtos estão com estoque baixo?",
        "quando chega o próximo pedido do fornecedor?",
        "me mostra o inventário completo",
        "tem disponibilidade do notebook Dell?",
        "qual é o prazo de entrega da Logitech?",
        "preciso de informações sobre o fornecedor Dell",
        "quais SKUs estão abaixo do mínimo?",
        "qual é a quantidade em estoque do monitor 27?",
        "quando foi o último recebimento de mercadoria?",
        "qual o valor total do estoque?",
        "temos teclado mecânico disponível?",
        "qual é o lead time do fornecedor de monitores?",
        "me mostra os produtos com vencimento próximo",
        "qual é a curva ABC do estoque?",
    ],
    "vendas": [
        "qual foi o total de vendas do mês?",
        "me mostra as comissões da Juliana",
        "como está o pipeline de vendas?",
        "quais vendedores bateram a meta?",
        "qual é a taxa de conversão do funil?",
        "quanto a Ana vendeu no mês passado?",
        "me mostra os negócios em fase de fechamento",
        "qual é o ticket médio das vendas?",
        "quem são os top 3 vendedores do mês?",
        "qual é o churn rate dos clientes?",
        "me mostra as oportunidades em negociação",
        "qual é o forecast para o próximo mês?",
        "qual foi o NPS do último trimestre?",
        "quantos clientes novos foram fechados?",
        "qual é o MRR atual da empresa?",
    ],
}

def main():
    print(f"Conectando ao Qdrant em {QDRANT_HOST}:{QDRANT_PORT}...")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY or None)
    
    print(f"Carregando modelo SBERT: {SBERT_MODEL}")
    embedder = SentenceTransformer(SBERT_MODEL)
    
    # Recria a collection
    try:
        client.delete_collection(COLLECTION)
        print(f"Collection '{COLLECTION}' removida.")
    except:
        pass
    
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
    print(f"Collection '{COLLECTION}' criada.")
    
    points = []
    for domain, examples in ROUTING_EXAMPLES.items():
        print(f"  Gerando embeddings para {domain} ({len(examples)} exemplos)...")
        vectors = embedder.encode(examples)
        for query, vector in zip(examples, vectors):
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={"domain": domain, "example_query": query},
            ))
    
    client.upsert(collection_name=COLLECTION, points=points)
    total = sum(len(v) for v in ROUTING_EXAMPLES.values())
    print(f"\n✅ {total} exemplos inseridos no Qdrant (collection: '{COLLECTION}').")
    print("Roteamento semântico pronto.")

if __name__ == "__main__":
    main()
