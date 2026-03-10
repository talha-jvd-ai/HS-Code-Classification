from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from typing import List, Dict, Optional
import uuid

from app.config import get_settings

settings = get_settings()

# Initialize Qdrant client
client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def init_collections():
    """Initialize Qdrant collections if they don't exist"""
    collections = [
        settings.qdrant_collection_training,
        settings.qdrant_collection_corrections
    ]
    
    for collection_name in collections:
        try:
            # Check if collection exists
            client.get_collection(collection_name)
            print(f"Collection '{collection_name}' already exists")
        except Exception:
            # Create collection
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
            )
            print(f"Created collection '{collection_name}'")


def insert_training_data(
    description_original: str,
    description_enhanced: str,
    hs_code: str,
    country: str,
    embedding: List[float],
    enhancement_quality: int = 5,
    row_id: Optional[int] = None
) -> str:
    """
    Insert a training example into the training collection
    
    Args:
        description_original: Original description
        description_enhanced: Enhanced description
        hs_code: HS code (10 digits)
        country: Country of origin
        embedding: Embedding vector
        enhancement_quality: Quality score 1-10
        row_id: Optional source row ID
        
    Returns:
        Point ID
    """
    point_id = str(uuid.uuid4())
    
    # Extract 8-digit code
    hs_code_8digit = hs_code[:8] if len(hs_code) >= 8 else hs_code
    
    point = PointStruct(
        id=point_id,
        vector=embedding,
        payload={
            "description_original": description_original,
            "description_enhanced": description_enhanced,
            "hs_code": hs_code,
            "hs_code_8digit": hs_code_8digit,
            "country": country,
            "enhancement_quality": enhancement_quality,
            "source": "training"
        }
    )
    
    client.upsert(
        collection_name=settings.qdrant_collection_training,
        points=[point]
    )
    
    return point_id


def insert_correction(
    description: str,
    hs_code: str,
    country: str,
    embedding: List[float],
    confidence: float
) -> str:
    """
    Insert a user-confirmed correction into the corrections collection
    This takes priority over training data
    
    Args:
        description: Description (original or enhanced)
        hs_code: Confirmed HS code
        country: Country of origin
        embedding: Embedding vector
        confidence: Confidence score
        
    Returns:
        Point ID
    """
    point_id = str(uuid.uuid4())
    hs_code_8digit = hs_code[:8] if len(hs_code) >= 8 else hs_code
    
    point = PointStruct(
        id=point_id,
        vector=embedding,
        payload={
            "description": description,
            "hs_code": hs_code,
            "hs_code_8digit": hs_code_8digit,
            "country": country,
            "confidence": confidence,
            "source": "user_correction"
        }
    )
    
    client.upsert(
        collection_name=settings.qdrant_collection_corrections,
        points=[point]
    )
    
    return point_id


def search_similar(
    embedding: List[float],
    country: Optional[str] = None,
    limit: int = 10,
    collection_name: Optional[str] = None
) -> List[Dict]:
    """
    Search for similar items in the vector database
    
    Args:
        embedding: Query embedding vector
        country: Optional country filter
        limit: Number of results to return
        collection_name: Which collection to search (default: training)
        
    Returns:
        List of similar items with scores
    """
    if collection_name is None:
        collection_name = settings.qdrant_collection_training
    
    # Build filter if country is provided
    query_filter = None
    if country:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="country",
                    match=MatchValue(value=country)
                )
            ]
        )
    
    try:
        results = client.query_points(
        collection_name=collection_name,
        query=embedding,
        query_filter=query_filter,
        limit=limit,
        with_payload=True
        ).points
        
        return [
            {
                "id": result.id,
                "score": result.score,
                "payload": result.payload
            }
            for result in results
        ]
    except Exception as e:
        print(f"Search failed: {e}")
        return []


def search_both_collections(
    embedding: List[float],
    country: Optional[str] = None,
    limit_per_collection: int = 10
) -> Dict[str, List[Dict]]:
    """
    Search both corrections and training collections
    Corrections are checked first and have higher priority
    
    Args:
        embedding: Query embedding
        country: Optional country filter
        limit_per_collection: Results per collection
        
    Returns:
        Dict with results from both collections
    """
    corrections = search_similar(
        embedding=embedding,
        country=country,
        limit=limit_per_collection,
        collection_name=settings.qdrant_collection_corrections
    )
    
    training = search_similar(
        embedding=embedding,
        country=country,
        limit=limit_per_collection,
        collection_name=settings.qdrant_collection_training
    )
    
    return {
        "corrections": corrections,
        "training": training
    }


def get_collection_stats() -> Dict:
    """Get statistics about collections"""
    stats = {}
    
    for collection_name in [settings.qdrant_collection_training, settings.qdrant_collection_corrections]:
        try:
            info = client.get_collection(collection_name)
            stats[collection_name] = {
                "vectors_count": info.points_count,
                "status": info.status
            }
        except Exception as e:
            stats[collection_name] = {"error": str(e)}
    
    return stats


def test_connection() -> bool:
    """Test Qdrant connection"""
    try:
        client.get_collections()
        return True
    except Exception as e:
        print(f"Qdrant connection failed: {e}")
        return False