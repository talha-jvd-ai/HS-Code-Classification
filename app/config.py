from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # OpenAI
    openai_api_key: str
    
    # Database
    database_url: str
    
    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection_training: str = "hs_training"
    qdrant_collection_corrections: str = "hs_corrections"
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    
    # Classification
    confidence_threshold: float = 80.0
    top_k_results: int = 10
    enhancement_min_length: int = 15
    
    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()