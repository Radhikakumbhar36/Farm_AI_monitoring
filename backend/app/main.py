from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Depends, HTTPException
from .config import APP_HOST, APP_PORT
from .db.session import SessionLocal
from .api import ingest, predict, admin

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

app = FastAPI(title="GoDhan AI Backend")

app.include_router(ingest.router, prefix="/ingest", tags=["ingest"])
app.include_router(predict.router, prefix="/predict", tags=["predict"])
app.include_router(admin.router, prefix="/admin", tags=["admin"])

# New endpoints for frontend
from .api.cattle import router as cattle_router
from .api.rag import router as rag_router

app.include_router(cattle_router, prefix="/api/cattle", tags=["cattle"])
app.include_router(rag_router, prefix="/api/rag", tags=["rag"])
