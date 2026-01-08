import os
from langchain_openai import ChatOpenAI
from langchain_classic.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# --- CONSTANTS ---
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTOR_DB_PATH = str(PROJECT_ROOT / "chroma_db")
DATA_DIR = PROJECT_ROOT / "data"
RAG_DB_DIR = str(PROJECT_ROOT / "data" / "icf_vector_db")
API_KEY_OPENAI = os.getenv("OPENAI_API_KEY")
API_KEY_GOOGLE = os.getenv("GOOGLE_API_KEY")
API_KEY = API_KEY_OPENAI


# --- CACHING ---
# Creates a local file to store LLM responses
set_llm_cache(SQLiteCache(database_path=".langchain.db"))

def get_llm(model: str = LLM_MODEL, temperature: float = 0, api_key: str = API_KEY) -> ChatOpenAI:
    """Factory to build the LLM client."""
    return ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
