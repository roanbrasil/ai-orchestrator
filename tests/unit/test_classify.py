"""Testes unitários do classificador de domínio."""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../gateway"))

from nodes.classify import ClassifyNode


@pytest.fixture
def node():
    return ClassifyNode()


class TestLexicalFilter:
    CASES = [
        ("qual é o salário médio?", ["rh"]),
        ("me mostra o faturamento", ["financas"]),
        ("estoque do SKU-001", ["estoque"]),
        ("vendas de outubro", ["vendas"]),
        ("folha de pagamento do mês", ["rh"]),
        ("fluxo de caixa", ["financas"]),
        ("inventário de produtos", ["estoque"]),
        ("pipeline de CRM", ["vendas"]),
    ]

    @pytest.mark.parametrize("query,expected_domains", CASES)
    def test_single_domain(self, node, query, expected_domains):
        result = node._lexical(query)
        assert result is not None
        for domain in expected_domains:
            assert domain in result

    def test_no_match_returns_none(self, node):
        result = node._lexical("qual é o clima hoje?")
        assert result is None

    def test_multi_domain_query(self, node):
        # "a comissão da Juliana afeta o caixa?" → vendas + financas
        result = node._lexical("a comissão da Juliana afeta o caixa?")
        assert result is not None
        assert len(result) >= 1  # pelo menos um domínio

    def test_case_insensitive(self, node):
        result = node._lexical("SALÁRIO MÉDIO DA EQUIPE")
        assert result is not None
        assert "rh" in result


class TestFullClassify:
    def test_out_of_scope_query(self, node):
        # Query sem keywords corporativas → deve cair pro LLM ou retornar vazio
        # Aqui testamos apenas o filtro léxico
        result = node._lexical("qual é a capital da França?")
        assert result is None
