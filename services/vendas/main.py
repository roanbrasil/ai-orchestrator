"""Microsserviço de Vendas — FastAPI + SQLite WAL"""
from __future__ import annotations
import os
from fastapi import Depends, FastAPI, HTTPException, Header
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./vendas.db")
INTERNAL_KEY = os.environ.get("INTERNAL_SERVICE_KEY", "")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
with engine.connect() as conn:
    conn.execute(text("PRAGMA journal_mode=WAL"))
SessionLocal = sessionmaker(bind=engine)
app = FastAPI(title="Vendas Service", version="1.0.0")

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

def verify_internal_key(x_internal_key: str = Header(...)):
    if x_internal_key != INTERNAL_KEY:
        raise HTTPException(status_code=403, detail="Forbidden")

@app.on_event("startup")
def init_db():
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS sales (
                id INTEGER PRIMARY KEY, seller TEXT, period TEXT,
                amount REAL, deals_closed INTEGER, goal REAL
            )
        """))
        conn.execute(text("""
            INSERT OR IGNORE INTO sales(id,seller,period,amount,deals_closed,goal)
            VALUES
              (1,'Juliana Costa','current_month',85000.00,12,80000.00),
              (2,'Roberto Lima','current_month',72000.00,9,80000.00),
              (3,'Ana Rodrigues','current_month',91000.00,14,80000.00),
              (4,'Juliana Costa','last_month',78000.00,11,80000.00)
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS pipeline (
                id INTEGER PRIMARY KEY, stage TEXT, opportunities INTEGER,
                estimated_value REAL
            )
        """))
        conn.execute(text("""
            INSERT OR IGNORE INTO pipeline(id,stage,opportunities,estimated_value)
            VALUES
              (1,'Prospecção',42,2100000),
              (2,'Qualificação',28,1400000),
              (3,'Proposta',15,900000),
              (4,'Negociação',8,480000),
              (5,'Fechamento',3,210000)
        """))
        conn.commit()

@app.get("/health")
def health(): return {"status": "ok", "service": "vendas"}

@app.get("/sales", dependencies=[Depends(verify_internal_key)])
def get_sales(period: str = "current_month", seller: str = "", db: Session = Depends(get_db)):
    q = "SELECT seller,period,amount,deals_closed,goal FROM sales WHERE period=:p"
    params: dict = {"p": period}
    if seller:
        q += " AND LOWER(seller) LIKE :s"; params["s"] = f"%{seller.lower()}%"
    rows = db.execute(text(q), params).fetchall()
    return {"period": period, "sellers": [
        {"seller": r.seller, "amount": r.amount, "deals": r.deals_closed,
         "goal": r.goal, "achievement_pct": round(r.amount/r.goal*100, 1)} for r in rows
    ], "total": sum(r.amount for r in rows)}

@app.get("/commissions", dependencies=[Depends(verify_internal_key)])
def get_commissions(seller: str, period: str = "current_month", db: Session = Depends(get_db)):
    row = db.execute(
        text("SELECT seller,amount FROM sales WHERE LOWER(seller) LIKE :s AND period=:p"),
        {"s": f"%{seller.lower()}%", "p": period}
    ).fetchone()
    if not row:
        return {"seller": seller, "period": period, "commission": 0}
    commission_rate = 0.04  # 4% de comissão
    return {"seller": row.seller, "period": period, "sales_amount": row.amount,
            "commission_rate_pct": commission_rate * 100,
            "commission_amount": round(row.amount * commission_rate, 2), "currency": "BRL"}

@app.get("/pipeline", dependencies=[Depends(verify_internal_key)])
def get_pipeline(stage: str = "", db: Session = Depends(get_db)):
    q = "SELECT stage,opportunities,estimated_value FROM pipeline"
    params: dict = {}
    if stage:
        q += " WHERE LOWER(stage)=:s"; params["s"] = stage.lower()
    rows = db.execute(text(q), params).fetchall()
    return {"stages": [{"stage": r.stage, "opportunities": r.opportunities,
                         "estimated_value": r.estimated_value} for r in rows],
            "total_estimated": sum(r.estimated_value for r in rows)}
