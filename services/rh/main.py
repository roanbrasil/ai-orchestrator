"""Microsserviço de RH — FastAPI + SQLite WAL"""
from __future__ import annotations
import os
from fastapi import Depends, FastAPI, HTTPException, Header
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./rh.db")
INTERNAL_KEY = os.environ.get("INTERNAL_SERVICE_KEY", "")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
with engine.connect() as conn:
    conn.execute(text("PRAGMA journal_mode=WAL"))
SessionLocal = sessionmaker(bind=engine)
app = FastAPI(title="RH Service", version="1.0.0")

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
            CREATE TABLE IF NOT EXISTS employees (
                id INTEGER PRIMARY KEY, name TEXT, department TEXT,
                salary REAL, vacation_accrued INTEGER DEFAULT 30,
                vacation_used INTEGER DEFAULT 0, status TEXT DEFAULT 'ativo'
            )
        """))
        conn.execute(text("""
            INSERT OR IGNORE INTO employees(id,name,department,salary,vacation_accrued,vacation_used)
            VALUES
              (1,'Ana Silva','TI',8500.00,30,10),
              (2,'Juliana Costa','Vendas',6200.00,30,5),
              (3,'Carlos Mendes','Financas',9200.00,30,15),
              (4,'Pedro Alves','RH',7100.00,30,0),
              (5,'Maria Souza','Marketing',6800.00,30,20)
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS departments (
                id INTEGER PRIMARY KEY, name TEXT UNIQUE, headcount INTEGER
            )
        """))
        conn.execute(text("""
            INSERT OR IGNORE INTO departments(id,name,headcount)
            VALUES (1,'TI',12),(2,'Vendas',18),(3,'Financas',8),(4,'RH',5),(5,'Marketing',9)
        """))
        conn.commit()

@app.get("/health")
def health(): return {"status": "ok", "service": "rh"}

@app.get("/employees/search", dependencies=[Depends(verify_internal_key)])
def search_employee(name: str, db: Session = Depends(get_db)):
    rows = db.execute(
        text("SELECT id,name,department,status FROM employees WHERE LOWER(name) LIKE :n"),
        {"n": f"%{name.lower()}%"}
    ).fetchall()
    if not rows:
        return {"found": False, "employees": []}
    return {"found": True, "employees": [{"name": r.name, "department": r.department, "status": r.status} for r in rows]}

@app.get("/employees/vacation", dependencies=[Depends(verify_internal_key)])
def get_vacation(name: str, db: Session = Depends(get_db)):
    row = db.execute(
        text("SELECT name,vacation_accrued,vacation_used FROM employees WHERE LOWER(name) LIKE :n"),
        {"n": f"%{name.lower()}%"}
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Funcionário não encontrado")
    balance = max(0, min(row.vacation_accrued - row.vacation_used, 60))
    return {"employee": row.name, "vacation_balance_days": balance, "accrued": row.vacation_accrued, "used": row.vacation_used}

@app.get("/payroll", dependencies=[Depends(verify_internal_key)])
def get_payroll(period: str = "current_month", department: str = "", db: Session = Depends(get_db)):
    q = "SELECT department, SUM(salary) as total, COUNT(*) as count FROM employees WHERE status='ativo'"
    params: dict = {}
    if department:
        q += " AND LOWER(department)=:d"
        params["d"] = department.lower()
    q += " GROUP BY department"
    rows = db.execute(text(q), params).fetchall()
    total = sum(r.total for r in rows)
    return {"period": period, "total_payroll": total, "currency": "BRL",
            "by_department": [{"department": r.department, "total": r.total, "headcount": r.count} for r in rows]}

@app.get("/headcount", dependencies=[Depends(verify_internal_key)])
def get_headcount(department: str = "", db: Session = Depends(get_db)):
    q = "SELECT name, headcount FROM departments"
    params: dict = {}
    if department:
        q += " WHERE LOWER(name)=:d"
        params["d"] = department.lower()
    rows = db.execute(text(q), params).fetchall()
    return {"departments": [{"name": r.name, "headcount": r.headcount} for r in rows],
            "total": sum(r.headcount for r in rows)}
