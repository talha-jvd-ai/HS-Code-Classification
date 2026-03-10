from openai import OpenAI
from typing import Dict
import json
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

settings = get_settings()
client = OpenAI(api_key=settings.openai_api_key)


def assess_description_quality(description: str) -> Dict:
    """
    Assess the quality of a description and identify missing attributes
    
    Args:
        description: Item description to assess
        
    Returns:
        Dict with quality_score (1-10) and missing attributes
    """
    prompt = f"""Analyze this customs product description: "{description}"

For customs classification, assess what information is present and missing.

Required attributes:
- Material/composition (e.g., cotton, steel, plastic)
- Purpose/function (e.g., clothing, tool, decoration)
- Type/category (e.g., jacket, sword, document)
- Physical properties (e.g., size, weight, dimensions)

Return ONLY a JSON object with this structure:
{{
    "quality_score": <1-10>,
    "missing": ["list", "of", "missing", "attributes"],
    "present": ["list", "of", "present", "attributes"]
}}

Score guide:
- 9-10: Complete description with all key attributes
- 7-8: Good description, minor details missing
- 4-6: Basic description, needs enhancement
- 1-3: Very incomplete, critical info missing

Be strict - most short descriptions should score 3-5."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200
        )
        
        result_text = response.choices[0].message.content.strip()
        # Remove markdown code blocks if present
        result_text = result_text.replace("```json", "").replace("```", "").strip()
        
        result = json.loads(result_text)
        return result
    
    except Exception as e:
        print(f" Quality assessment failed: {e}")
        # Return conservative default
        return {
            "quality_score": 5,
            "missing": ["material", "purpose"],
            "present": []
        }


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=5))
def enhance_description(description: str, country: str) -> Dict:
    """
    Enhance a description by expanding it with contextual information
    Only adds information that can be reasonably inferred, doesn't invent facts
    
    Args:
        description: Original description
        country: Country of origin
        
    Returns:
        Dict with enhanced_description and quality_score
    """
    prompt = f"""You are a customs classification assistant. Enhance this product description for HS code classification.

Original description: "{description}"
Country of origin: {country}

Rules:
1. DO NOT invent specific details (materials, dimensions, brands)
2. DO add general category/type information if obvious
3. DO add standard terminology used in customs classification
4. Keep it factual and conservative
5. If description is already good, return it unchanged

Example:
- "JACKET" → "JACKET, textile outerwear garment"
- "SWORD" → "SWORD, weapon or decorative item" (don't invent material)
- "DOC" → "DOCUMENT, printed matter"

Return ONLY a JSON object:
{{
    "enhanced_description": "your enhanced description here",
    "changes_made": "brief explanation of what you added"
}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=150
        )
        
        result_text = response.choices[0].message.content.strip()
        result_text = result_text.replace("```json", "").replace("```", "").strip()
        
        result = json.loads(result_text)
        return {
            "enhanced_description": result["enhanced_description"],
            "changes_made": result.get("changes_made", "")
        }
    
    except Exception as e:
        print(f" Enhancement failed: {e}, using original")
        return {
            "enhanced_description": description,
            "changes_made": "No changes - enhancement failed"
        }


def process_description(description: str, country: str) -> Dict:
    """
    Main description processing pipeline
    
    Args:
        description: Original description
        country: Country of origin
        
    Returns:
        Dict with processed description, quality score, and metadata
    """
    # Step 1: Assess quality
    assessment = assess_description_quality(description)
    quality_score = assessment["quality_score"]
    
    # Step 2: Decide on enhancement strategy
    if quality_score >= 7:
        # Good enough, use as-is
        return {
            "original": description,
            "enhanced": description,
            "quality_score": quality_score,
            "needs_user_input": False,
            "missing_attributes": assessment.get("missing", [])
        }
    
    elif quality_score >= 4:
        # Moderate quality - enhance automatically
        enhancement = enhance_description(description, country)
        return {
            "original": description,
            "enhanced": enhancement["enhanced_description"],
            "quality_score": quality_score,
            "needs_user_input": False,
            "missing_attributes": assessment.get("missing", []),
            "changes_made": enhancement.get("changes_made", "")
        }
    
    else:
        # Low quality - flag for user input but provide best attempt
        enhancement = enhance_description(description, country)
        return {
            "original": description,
            "enhanced": enhancement["enhanced_description"],
            "quality_score": quality_score,
            "needs_user_input": True,
            "missing_attributes": assessment.get("missing", []),
            "changes_made": enhancement.get("changes_made", ""),
            "warning": "Description quality is low. User input recommended."
        }