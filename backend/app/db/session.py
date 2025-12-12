from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from ..config import DATABASE_URL

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from ..config import DATABASE_URL

# Build DB URL with a helpful fallback for Postgres driver selection.
db_url = DATABASE_URL or "sqlite:///./test.db"

# If the URL is the generic postgres scheme, prefer psycopg (psycopg3)
# if available, otherwise fall back to psycopg2 if installed. This avoids
# an immediate ModuleNotFoundError when a different Postgres driver is
# present than SQLAlchemy expects by default.
if isinstance(db_url, str) and db_url.startswith("postgresql://"):
	try:
		import psycopg  # psycopg v3
		db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)
	except Exception:
		try:
			import psycopg2  # psycopg2
			db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)
		except Exception:
			# Leave db_url unchanged; create_engine will raise a clear error.
			pass

engine = create_engine(db_url, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()
