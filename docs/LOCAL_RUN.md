# Local Development Setup & Run Guide

This guide covers how to set up and run the GoDhan AI project locally on Windows, Linux, or macOS.

## Prerequisites

- Python 3.9+
- pip or conda (conda recommended for Windows/FAISS)
- PostgreSQL (optional, for production database; SQLite is default for local dev)
- Git

## 1. Clone and Setup Virtual Environment

```bash
# Clone or navigate to project
cd d:\go-dhan-ai

# Create virtual environment (Windows)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Or use conda (recommended for Windows with FAISS)
conda create -n godhan python=3.11 -y
conda activate godhan
conda install -c pytorch pytorch cpuonly -y
conda install -c pytorch faiss-cpu -y
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note on Windows with FAISS:**
- If `faiss-cpu` fails via pip, prefer conda: `conda install -c pytorch faiss-cpu`
- PyTorch CPU wheel is also helpful: `conda install -c pytorch pytorch cpuonly`

## 3. Create Database Tables

```bash
$env:DATABASE_URL = 'sqlite:///./dev.db'
python -c "from backend.app.db.session import engine; from backend.app.db import models; models.Base.metadata.create_all(bind=engine)"
```

This creates SQLite tables (default for local dev).

## 4. Create Dummy Model

```bash
python .\ml\models\make_dummy_model.py
```

Creates `ml/models/xgb_disease_v1.pkl` with a tiny XGBoost ensemble for testing.

## 5. Seed Sample Data

```bash
$env:DATABASE_URL = 'sqlite:///./dev.db'
python .\scripts\seed_sample_data.py
```

Populates the database with:
- 1 sample cattle
- 14 days of weight, milk, feed, and observation data
- Environment logs
- Feature snapshot and prediction

## 6. (Optional) Build RAG Index

If you want to use the RAG query endpoint with FAISS (full-text embedding search):

```bash
$env:DATABASE_URL = 'sqlite:///./dev.db'
python .\scripts\build_rag_index.py
```

Creates `ragr/index.faiss` and `ragr/index.faiss.meta.json`. Without this, the RAG endpoint will fall back to TF-IDF (which uses scikit-learn, already installed).

## 7. Start Backend API

Open a terminal:

```bash
$env:DATABASE_URL = 'sqlite:///./dev.db'
uvicorn backend.app.main:app --reload --port 8000
```

Visit http://127.0.0.1:8000/docs for interactive API docs (Swagger UI).

**Key endpoints:**
- `POST /predict` — Run a prediction
- `GET /api/cattle/` — List cattle
- `GET /api/cattle/{id}/snapshots` — List snapshots for a cattle
- `POST /api/rag/query` — Query RAG (returns top-k relevant docs)
- `POST /ingest/daily` — Ingest daily readings

## 8. Start Streamlit Frontend

Open a new terminal:

```bash
$env:API_URL = 'http://127.0.0.1:8000'
streamlit run streamlit_app/app.py
```

Visit http://localhost:8501 to:
- View cattle and snapshots
- Run predictions
- Ask the RAG assistant questions
- View prediction results

## Testing the Full Pipeline

1. **Seed data** (Step 5) creates a cattle and sample data.
2. **Check backend** at http://127.0.0.1:8000/docs:
   - Try `GET /api/cattle/` to see the seeded cattle.
   - Try `POST /predict` with `{"cattle_id": 1, "snapshot_date": "2025-12-10", "horizon_days": 3}`.
3. **Check frontend** at http://localhost:8501:
   - Select the cattle (id=1) from the dropdown.
   - View its snapshots and features.
   - Run a prediction using the UI.
   - Ask a question via RAG (e.g., "What are signs of mastitis?").

## Using PostgreSQL (Optional, Production)

To use PostgreSQL instead of SQLite:

1. Install PostgreSQL 15+ and create a database:
   ```sql
   createdb godhan
   ```

2. Update `.env`:
   ```env
   DATABASE_URL=postgresql://postgres:password@localhost:5432/godhan
   ```

3. (Optional) Install pgvector extension for vector searches:
   ```sql
   CREATE EXTENSION vector;
   ```

4. Recreate tables:
   ```bash
   python -c "from backend.app.db.session import engine; from backend.app.db import models; models.Base.metadata.drop_all(bind=engine); models.Base.metadata.create_all(bind=engine)"
   ```

## Docker Compose (Optional, Full Stack)

To run the full stack locally (Postgres, Redis, backend, frontend):

```bash
docker-compose up -d
# Postgres on port 5432, Redis on port 6379
```

Then update `.env` to use the Postgres connection and run the backend.

## Troubleshooting

### ModuleNotFoundError: No module named 'backend'

- Ensure you're running from the repo root.
- Ensure the virtual environment is activated.
- The scripts automatically add the repo root to `sys.path`.

### FAISS installation fails on Windows

- Use conda: `conda install -c pytorch faiss-cpu`
- Ensure PyTorch is installed: `conda install -c pytorch pytorch cpuonly`

### Backend won't start (import error)

- Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check that `.env` has `DATABASE_URL=sqlite:///./dev.db`

### Streamlit can't connect to backend

- Ensure backend is running on port 8000.
- Set `API_URL` environment variable if backend is on a different host/port:
  ```bash
  $env:API_URL = 'http://127.0.0.1:8000'
  ```

### RAG endpoint returns empty results

- Build the index: `python scripts/build_rag_index.py`
- Or ensure scikit-learn is installed (TF-IDF fallback).
- Check that documents exist in `ragr/prompts` or `docs`.

## Next Steps

- **Add tests:** `pytest backend/tests/ ml/tests/`
- **CI/CD:** Add GitHub Actions workflow to run tests on push.
- **Production:** Deploy with Docker, set up Postgres, Redis, and orchestration (Celery/Prefect).
- **RAG enhancements:** Integrate with an LLM (Ollama, OpenAI) to generate responses.

## Summary Commands (Quick Start)

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
$env:DATABASE_URL = 'sqlite:///./dev.db'
python .\ml\models\make_dummy_model.py
python .\scripts\seed_sample_data.py
python .\scripts\build_rag_index.py  # optional

# Terminal 1: Backend
uvicorn backend.app.main:app --reload --port 8000

# Terminal 2: Frontend
$env:API_URL = 'http://127.0.0.1:8000'
streamlit run streamlit_app/app.py
```

Visit http://localhost:8501 and start exploring!
