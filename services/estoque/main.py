"""Microsserviço de Estoque — FastAPI + SQLite WAL"""
from __future__ import annotations
import os
from fastapi import Depends, FastAPI, HTTPException, Header
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./estoque.db")
INTERNAL_KEY = os.environ.get("INTERNAL_SERVICE_KEY", "")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
with engine.connect() as conn:
    conn.execute(text("PRAGMA journal_mode=WAL"))
SessionLocal = sessionmaker(bind=engine)
app = FastAPI(title="Estoque Service", version="1.0.0")

def get_db():
    db = SessionLocal(); 
    try: yield db
    finally: db.close()

def verify_internal_key(x_internal_key: str = Header(...)):
    if x_internal_key != INTERNAL_KEY:
        raise HTTPException(status_code=403, detail="Forbidden")

@app.on_event("startup")
def init_db():
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY, sku TEXT UNIQUE, name TEXT,
                quantity INTEGER, min_quantity INTEGER DEFAULT 10,
                supplier TEXT, unit_price REAL
            )
        """))
        conn.execute(text("""
            INSERT OR IGNORE INTO products(id,sku,name,quantity,min_quantity,supplier,unit_price)
            VALUES
              (1,'SKU-001','Notebook Dell i7',45,5,'Dell Brasil',4200.00),
              (2,'SKU-002','Mouse Logitech MX',8,15,'Logitech',180.00),
              (3,'SKU-003','Monitor 27" LG',22,10,'LG Electronics',1350.00),
              (4,'SKU-004','Teclado Mecânico',3,10,'Keychron',420.00),
              (5,'SKU-005','Headset Sony WH',15,8,'Sony Brasil',650.00)
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS suppliers (
                id INTEGER PRIMARY KEY, name TEXT UNIQUE,
                contact TEXT, lead_time_days INTEGER
            )
        """))
        conn.execute(text("""
            INSERT OR IGNORE INTO suppliers(id,name,contact,lead_time_days)
            VALUES
              (1,'Dell Brasil','vendas@dell.com.br',7),
              (2,'Logitech','partners@logitech.com',14),
              (3,'LG Electronics','b2b@lge.com.br',10)
        """))
        conn.commit()

@app.get("/health")
def health(): return {"status": "ok", "service": "estoque"}

@app.get("/stock", dependencies=[Depends(verify_internal_key)])
def get_stock(sku: str = "", name: str = "", db: Session = Depends(get_db)):
    q = "SELECT sku,name,quantity,min_quantity,supplier,unit_price FROM products WHERE 1=1"
    params: dict = {}
    if sku:
        q += " AND UPPER(sku)=:s"; params["s"] = sku.upper()
    if name:
        q += " AND LOWER(name) LIKE :n"; params["n"] = f"%{name.lower()}%"
    rows = db.execute(text(q), params).fetchall()
    result = [{"sku": r.sku, "name": r.name, "quantity": r.quantity,
               "min_quantity": r.min_quantity, "status": "ok" if r.quantity >= r.min_quantity else "baixo",
               "supplier": r.supplier, "unit_price": r.unit_price} for r in rows]
    return {"products": result, "count": len(result)}

@app.get("/alerts/low-stock", dependencies=[Depends(verify_internal_key)])
def low_stock(threshold: int = 10, db: Session = Depends(get_db)):
    rows = db.execute(
        text("SELECT sku,name,quantity,min_quantity,supplier FROM products WHERE quantity < :t"),
        {"t": threshold}
    ).fetchall()
    return {"alerts": [{"sku": r.sku, "name": r.name, "current": r.quantity,
                         "minimum": r.min_quantity, "supplier": r.supplier} for r in rows],
            "count": len(rows)}

@app.get("/suppliers/search", dependencies=[Depends(verify_internal_key)])
def get_supplier(name: str, db: Session = Depends(get_db)):
    rows = db.execute(
        text("SELECT name,contact,lead_time_days FROM suppliers WHERE LOWER(name) LIKE :n"),
        {"n": f"%{name.lower()}%"}
    ).fetchall()
    return {"suppliers": [{"name": r.name, "contact": r.contact, "lead_time_days": r.lead_time_days} for r in rows]}
