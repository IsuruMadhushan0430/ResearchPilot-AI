import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "research_chunks"
)

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from .env")

if not QDRANT_URL:
    raise ValueError("QDRANT_URL is missing from .env")