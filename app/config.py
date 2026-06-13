"""Central configuration. Reads from environment / .env file."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
LANCE_DIR = DATA_DIR / "lance"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    # --- LLM provider: which engine answers questions and acts as the distill teacher ---
    # "ollama" = fully local; "anthropic" = Claude API (needs anthropic_api_key)
    llm_provider: str = "ollama"

    # Ollama settings (used when llm_provider == "ollama")
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Anthropic settings (used when llm_provider == "anthropic")
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-4-8"

    # --- Embeddings (always local, CPU-friendly) ---
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Retrieval / chunking ---
    chunk_size: int = 900          # characters per chunk (~200-250 tokens)
    chunk_overlap: int = 150
    top_k: int = 5                 # chunks retrieved per query

    # --- Distillation (Tier 0: teacher -> Q&A pairs -> back into the DB) ---
    distill_questions_per_chunk: int = 3


settings = Settings()
