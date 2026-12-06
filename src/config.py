# src/config.py

# imports
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr
# project root path
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # project
    app_name: str = "CvJobMatching"
    env: str = Field(default="dev", pattern="^(dev|staging|prod)$")

    # paths
    src_dir: Path = BASE_DIR / "src"
    tests_dir: Path = BASE_DIR / "tests"

    # .env
    fastembed_cache_path: Path = BASE_DIR / ".cache/fastembed"
    # parser
    max_pages: int = 2
    min_words: int = 30
    allowed_extension: str = ".pdf"
    # embedder
    dense_model: str = "jinaai/jina-embeddings-v2-base-en"
    dense_model_dim: int = 768
    sparse_model: str = "Qdrant/bm25"
    
    #vector db
    qdrant_url: str
    qdrant_api_key: SecretStr
    qdrant_collection_name: str = "jobs"
    
    #llm
    gemini_api_key: SecretStr
    gemini_model: str = "gemini-3.5-flash-lite"
    


# to load settings only once, and call when needed.
@lru_cache
def get_settings() -> Settings:
    return Settings()


# ready to use in other files: settings.var_name
settings = get_settings()
