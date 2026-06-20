"""
Testes de integração para os microsserviços.
Requer containers rodando: docker compose up financas rh estoque vendas
"""
import pytest
import httpx
import os

BASE_URLS = {
    "financas": os.environ.get("FINANCAS_URL", "http://localhost:8101"),
    "rh": os.environ.get("RH_URL", "http://localhost:8102"),
    "estoque": os.environ.get("ESTOQUE_URL", "http://localhost:8103"),
    "vendas": os.environ.get("VENDAS_URL", "http://localhost:8104"),
}
INTERNAL_KEY = os.environ.get("INTERNAL_SERVICE_KEY", "test-key")
HEADERS = {"X-Internal-Key": INTERNAL_KEY}


@pytest.mark.parametrize("service,url", BASE_URLS.items())
def test_health(service, url):
    resp = httpx.get(f"{url}/health", timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_financas_revenue():
    resp = httpx.get(f"{BASE_URLS['financas']}/revenue", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "total" in data
    assert data["total"] > 0


def test_financas_requires_auth():
    resp = httpx.get(f"{BASE_URLS['financas']}/revenue", timeout=5)
    assert resp.status_code in (401, 403, 422)


def test_rh_employee_search():
    resp = httpx.get(f"{BASE_URLS['rh']}/employees/search?name=Ana", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "employees" in data


def test_rh_vacation():
    resp = httpx.get(f"{BASE_URLS['rh']}/employees/vacation?name=Ana", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "vacation_balance_days" in data
    assert data["vacation_balance_days"] >= 0


def test_estoque_stock_level():
    resp = httpx.get(f"{BASE_URLS['estoque']}/stock?sku=SKU-001", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "products" in data


def test_estoque_low_stock():
    resp = httpx.get(f"{BASE_URLS['estoque']}/alerts/low-stock?threshold=10", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "alerts" in data
    assert isinstance(data["alerts"], list)


def test_vendas_sales_report():
    resp = httpx.get(f"{BASE_URLS['vendas']}/sales?period=current_month", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "sellers" in data
    assert "total" in data


def test_vendas_commissions():
    resp = httpx.get(f"{BASE_URLS['vendas']}/commissions?seller=Juliana", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "commission_amount" in data


def test_vendas_pipeline():
    resp = httpx.get(f"{BASE_URLS['vendas']}/pipeline", headers=HEADERS, timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert "stages" in data
    assert len(data["stages"]) > 0
