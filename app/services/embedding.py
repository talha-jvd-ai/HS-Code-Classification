from openai import OpenAI
from typing import List
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

settings = get_settings()
client = OpenAI(api_key=settings.openai_api_key)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def generate_embedding(text: str) -> List[float]:
    """
    Generate embedding vector for text using OpenAI
    
    Args:
        text: Text to embed
        
    Returns:
        List of 1536 float values representing the embedding
    """
    try:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
            encoding_format="float"
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Embedding generation failed: {e}")
        raise


def prepare_text_for_embedding(description: str, country: str) -> str:
    """
    Prepare text for embedding by combining description and country
    
    Args:
        description: Item description
        country: Country of origin
        
    Returns:
        Combined text for embedding
    """
    return f"{description} origin {country}"


def test_openai_connection() -> bool:
    """Test OpenAI API connection"""
    try:
        generate_embedding("test")
        return True
    except Exception as e:
        print(f"OpenAI connection failed: {e}")
        return False