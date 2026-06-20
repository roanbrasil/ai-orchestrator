"""Microsserviço de Finanças — FastAPI + SQLite WAL"""
from __future__ import annotations

import os
from datetime import date
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Header
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./financas.db")
INTERNAL_KEY = os.environ.get("INTERNAL_SERVICE_KEY", "")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

# Ativa WAL mode para concorrência de leitura
with engine.connect() as conn:
    conn.execute(text("PRAGMA journal_mode=WAL"))

SessionLocal = sessionmaker(bind=engine)

app = FastAPI(title="Financas Service", version="1.0.0")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def verify_internal_key(x_internal_key: str = Header(...)):
    if x_internal_key != INTERNAL_KEY:
        raise HTTPException(status_code=403, detail="Forbidden")


@app.on_event("startup")
def init_db():
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS revenue (
                id INTEGER PRIMARY KEY,
                period TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT DEFAULT 'geral'
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY,
                period TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT NOT NULL
            )
        """))
        # Dados de exemplo
        conn.execute(text("""
            INSERT OR IGNORE INTO revenue(id, period, amount, category)
            VALUES
              (1, 'current_month', 1250000.00, 'produtos'),
              (2, 'last_month',    1180000.00, 'produtos'),
              (3, 'current_quarter', 3650000.00, 'produtos')
        """))
        conn.execute(text("""
            INSERT OR IGNORE INTO expenses(id, period, amount, category)
            VALUES
              (1, 'current_month', 450000.00, 'pessoal'),
              (2, 'current_month', 120000.00, 'infraestrutura'),
              (3, 'current_month',  80000.00, 'marketing')
        """))
        conn.commit()


@app.get("/health")
def health():
    return {"status": "ok", "service": "financas"}


@app.get("/revenue", dependencies=[Depends(verify_internal_key)])
def get_revenue(period: str = "current_month", db: Session = Depends(get_db)):
    rows = db.execute(
        text("SELECT period, SUM(amount) as total, category FROM revenue WHERE period=:p GROUP BY category"),
        {"p": period}
    ).fetchall()
    if not rows:
        return {"period": period, "total": 0, "breakdown": []}
    total = sum(r.total for r in rows)
    return {
        "period": period,
        "total": total,
        "currency": "BRL",
        "breakdown": [{"category": r.category, "amount": r.total} for r in rows],
    }


@app.get("/expenses", dependencies=[Depends(verify_internal_key)])
def get_expenses(period: str = "current_month", category: str = "", db: Session = Depends(get_db)):
    query = "SELECT period, amount, category FROM expenses WHERE period=:p"
    params: dict = {"p": period}
    if category:
        query += " AND category=:c"
        params["c"] = category
    rows = db.execute(text(query), params).fetchall()
    total = sum(r.amount for r in rows)
    return {
        "period": period,
        "total": total,
        "currency": "BRL",
        "breakdown": [{"category": r.category, "amount": r.amount} for r in rows],
    }


@app.get("/cash-flow", dependencies=[Depends(verify_internal_key)])
def get_cash_flow(period: str = "current_month", db: Session = Depends(get_db)):
    rev = db.execute(
        text("SELECT COALESCE(SUM(amount),0) as t FROM revenue WHERE period=:p"), {"p": period}
    ).fetchone()
    exp = db.execute(
        text("SELECT COALESCE(SUM(amount),0) as t FROM expenses WHERE period=:p"), {"p": period}
    ).fetchone()
    receita = rev.t if rev else 0
    despesa = exp.t if exp else 0
    return {
        "period": period,
        "receita": receita,
        "despesa": despesa,
        "saldo": receita - despesa,
        "currency": "BRL",
    }


@app.get("/budget-vs-actual", dependencies=[Depends(verify_internal_key)])
def get_budget_vs_actual(department: str = "", db: Session = Depends(get_db)):
    # Dados mockados para exemplo
    data = [
        {"department": "TI", "budget": 200000, "actual": 185000, "variance": -15000},
        {"department": "Marketing", "budget": 100000, "actual": 112000, "variance": 12000},
        {"department": "Vendas", "budget": 150000, "actual": 148000, "variance": -2000},
    ]
    if department:
        data = [d for d in data if d["department"].lower() == department.lower()]
    return {"department": department or "all", "data": data}
