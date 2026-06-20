"""Configuração global de testes."""
import os
import pytest

# Garante vars obrigatórias antes de qualquer import do gateway
os.environ.setdefault("ACCESS_TOKEN", "test-token")
os.environ.setdefault("INTERNAL_SERVICE_KEY", "test-key")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: testes que requerem containers rodando"
    )
