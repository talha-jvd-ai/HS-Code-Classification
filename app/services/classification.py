from typing import Dict, List, Tuple
import time
from collections import Counter

from app.services.embedding import generate_embedding, prepare_text_for_embedding
from app.services.enhancement import process_description
from app.services.qdrant_service import search_both_collections
from app.models import HSCodePrediction
from app.config import get_settings

settings = get_settings()


def calculate_confidence(
    similar_items: List[Dict],
    predicted_code: str,
    total_results: int = 10
) -> Tuple[float, float]:
    """Calculate confidence scores based on match frequency and similarity"""
    if not similar_items:
        return 0.0, 0.0
    
    predicted_8 = predicted_code[:8]
    predicted_10 = predicted_code
    
    # Count matches in top results
    matches_8 = sum(1 for item in similar_items 
                    if item["payload"]["hs_code_8digit"] == predicted_8)
    matches_10 = sum(1 for item in similar_items 
                     if item["payload"]["hs_code"] == predicted_10)
    
    # Base confidence from match percentage
    base_conf_8 = (matches_8 / len(similar_items)) * 100
    base_conf_10 = (matches_10 / len(similar_items)) * 100
    
    # Weight by top similarity score (0.5-1.0 range to avoid over-penalizing)
    top_similarity = similar_items[0]["score"]
    weight = 0.5 + (top_similarity * 0.5)  # Maps 0.0-1.0 similarity to 0.5-1.0 weight
    
    confidence_8 = base_conf_8 * weight
    confidence_10 = base_conf_10 * weight
    
    return round(min(confidence_8, 100), 2), round(min(confidence_10, 100), 2)


def rank_predictions(results: List[Dict]) -> List[HSCodePrediction]:
    """
    Rank and score predictions from search results
    
    Args:
        results: Combined results from both collections
        
    Returns:
        List of ranked HSCodePrediction objects
    """
    if not results:
        return []
    
    # Group by HS code and aggregate scores
    code_groups = {}
    
    for item in results:
        hs_code = item["payload"]["hs_code"]
        hs_code_8 = item["payload"]["hs_code_8digit"]
        score = item["score"]
        
        if hs_code not in code_groups:
            code_groups[hs_code] = {
                "hs_code": hs_code,
                "hs_code_8digit": hs_code_8,
                "scores": [],
                "similar_descriptions": []
            }
        
        code_groups[hs_code]["scores"].append(score)
        
        # Get description for reference
        desc = item["payload"].get("description_enhanced") or item["payload"].get("description_original", "")
        if desc and desc not in code_groups[hs_code]["similar_descriptions"]:
            code_groups[hs_code]["similar_descriptions"].append(desc)
    
    # Calculate aggregate confidence for each code
    predictions = []
    
    for code_data in code_groups.values():
        scores = code_data["scores"]
        avg_score = sum(scores) / len(scores)
        frequency = len(scores)
        
        # Combined confidence: average similarity * frequency boost
        base_confidence = avg_score * 100
        frequency_boost = min(frequency / 3, 1.0)  # Cap at 3 occurrences
        combined_confidence = base_confidence * (1 + frequency_boost * 0.2)
        
        # Calculate separate 8-digit and 10-digit confidences
        confidence_8, confidence_10 = calculate_confidence(
            [{"payload": {"hs_code_8digit": code_data["hs_code_8digit"], "hs_code": code_data["hs_code"]}, "score": s} for s in scores],
            code_data["hs_code"],
            len(results)
        )
        
        predictions.append(HSCodePrediction(
            hs_code=code_data["hs_code"],
            hs_code_8digit=code_data["hs_code_8digit"],
            confidence=round(combined_confidence, 2),
            confidence_8_digit=confidence_8,
            confidence_10_digit=confidence_10,
            similar_description=code_data["similar_descriptions"][0] if code_data["similar_descriptions"] else None
        ))
    
    # Sort by combined confidence
    predictions.sort(key=lambda x: x.confidence, reverse=True)
    
    return predictions


def classify_item(description: str, country: str) -> Dict:
    """
    Main classification pipeline for a single item
    
    Args:
        description: Item description
        country: Country of origin (2-letter code)
        
    Returns:
        Dict with classification results, timing, and metadata
    """
    start_time = time.time()
    
    # Step 1: Process description (assessment + enhancement)
    processed = process_description(description, country)
    enhanced_description = processed["enhanced"]
    quality_score = processed["quality_score"]
    
    # Step 2: Generate embedding
    text_for_embedding = prepare_text_for_embedding(enhanced_description, country)
    embedding = generate_embedding(text_for_embedding)
    
    # Step 3: Search both collections
    search_results = search_both_collections(
        embedding=embedding,
        country=country,
        limit_per_collection=settings.top_k_results
    )
    
    # Prioritize corrections over training data
    all_results = search_results["corrections"] + search_results["training"]
    
    # Step 4: Rank predictions
    predictions = rank_predictions(all_results)
    
    if not predictions:
        # No results found
        processing_time = int((time.time() - start_time) * 1000)
        return {
            "success": False,
            "error": "No similar items found in database",
            "enhanced_description": enhanced_description,
            "quality_score": quality_score,
            "processing_time_ms": processing_time
        }
    
    # Step 5: Determine if user selection is needed
    top_prediction = predictions[0]
    requires_selection = top_prediction.confidence_8_digit < settings.confidence_threshold
    
    processing_time = int((time.time() - start_time) * 1000)
    
    return {
        "success": True,
        "requires_selection": requires_selection,
        "predictions": predictions[:3],  # Top 3 for user selection
        "top_prediction": top_prediction,
        "enhanced_description": enhanced_description,
        "enhancement_quality": quality_score,
        "processing_time_ms": processing_time,
        "needs_user_input": processed.get("needs_user_input", False),
        "missing_attributes": processed.get("missing_attributes", [])
    }


def validate_hs_code(hs_code: str) -> bool:
    """
    Basic validation of HS code format
    
    Args:
        hs_code: HS code to validate
        
    Returns:
        True if valid format
    """
    # HS codes should be 8-10 digits
    if not hs_code:
        return False
    
    # Remove dots if present
    clean_code = hs_code.replace(".", "")
    
    # Check if numeric and correct length
    if not clean_code.isdigit():
        return False
    
    if len(clean_code) < 8 or len(clean_code) > 10:
        return False
    
    return True