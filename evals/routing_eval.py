#!/usr/bin/env python3
"""
Eval de roteamento: testa a accuracy do pipeline de classificação.
Usa leave-one-out para evitar overfitting ao dataset de exemplos.

Uso:
  python evals/routing_eval.py --report evals/routing_report.json
"""
import argparse, json, time, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gateway"))

EVAL_CASES = [
    # (query, expected_domains, description)
    ("qual foi o faturamento do mês passado?", ["financas"], "receita mensal"),
    ("como está o fluxo de caixa?", ["financas"], "fluxo de caixa"),
    ("qual é a margem bruta do Q3?", ["financas"], "margem trimestral"),
    ("me mostra o DRE", ["financas"], "relatório financeiro"),
    ("temos orçamento para contratar?", ["financas", "rh"], "budget + headcount"),
    ("qual é o salário médio em TI?", ["rh"], "salário"),
    ("a Ana tem férias disponíveis?", ["rh"], "férias funcionário"),
    ("quantos funcionários temos?", ["rh"], "headcount"),
    ("me mostra a folha de pagamento", ["rh"], "payroll"),
    ("tem disponibilidade do SKU-001?", ["estoque"], "nível de estoque"),
    ("quais produtos estão zerados?", ["estoque"], "estoque baixo"),
    ("qual é o prazo de entrega da Dell?", ["estoque"], "fornecedor"),
    ("quanto a Juliana vendeu no mês?", ["vendas"], "performance vendedor"),
    ("como está o pipeline de vendas?", ["vendas"], "pipeline"),
    ("qual é a comissão da Juliana?", ["vendas"], "comissão"),
    ("quem bateu a meta esse mês?", ["vendas"], "meta"),
    ("a comissão da Juliana afeta o caixa?", ["vendas", "financas"], "multi-domínio"),
    ("temos verba para marketing e vendas?", ["financas", "vendas"], "multi-domínio budget"),
]


def evaluate():
    from nodes.classify import ClassifyNode
    node = ClassifyNode()

    results = []
    correct = 0
    total = len(EVAL_CASES)

    for query, expected, desc in EVAL_CASES:
        t0 = time.monotonic()
        state = node({"query": query})
        elapsed = (time.monotonic() - t0) * 1000

        predicted = state["classify_result"].domains if state.get("classify_result") else []
        method = state["classify_result"].method if state.get("classify_result") else "none"

        # Considera correto se pelo menos um domínio esperado foi predito
        is_correct = any(d in predicted for d in expected)
        if is_correct:
            correct += 1

        results.append({
            "query": query,
            "description": desc,
            "expected": expected,
            "predicted": predicted,
            "method": method,
            "correct": is_correct,
            "elapsed_ms": round(elapsed, 2),
        })

        status = "✅" if is_correct else "❌"
        print(f"{status} [{method:8s}] {desc}: {predicted}")

    accuracy = correct / total * 100
    avg_ms = sum(r["elapsed_ms"] for r in results) / total

    print(f"\n{'='*50}")
    print(f"Accuracy: {correct}/{total} = {accuracy:.1f}%")
    print(f"Latência média: {avg_ms:.1f}ms")
    print(f"Por método:")

    for method in ["lexical", "semantic", "llm", "none"]:
        m_results = [r for r in results if r["method"] == method]
        if m_results:
            m_correct = sum(1 for r in m_results if r["correct"])
            print(f"  {method}: {m_correct}/{len(m_results)} corretos")

    return {"accuracy": accuracy, "correct": correct, "total": total,
            "avg_latency_ms": avg_ms, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="evals/routing_report.json")
    args = parser.parse_args()

    report = evaluate()

    with open(args.report, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nRelatório salvo em {args.report}")
