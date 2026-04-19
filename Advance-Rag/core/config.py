import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # App
    APP_ENV: str = os.getenv("APP_ENV", "development")
    DEBUG: bool = os.getenv("DEBUG", "True") == "True"

    # OpenAI
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

    # Vector Store
    FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "data/index/faiss_index")
    DATA_PATH: str = os.getenv("DATA_PATH", "data/documents")

    # Retrieval
    TOP_K: int = int(os.getenv("TOP_K", 5))


settings = Settings()