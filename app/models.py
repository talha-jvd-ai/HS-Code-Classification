from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class ClassificationRequest(BaseModel):
    """Request model for single item classification"""
    description: str = Field(..., min_length=1, max_length=500, description="Item description")
    country: str = Field(..., min_length=2, max_length=2, description="Country of origin (2-letter code)")


class HSCodePrediction(BaseModel):
    """Single HS code prediction with confidence"""
    hs_code: str
    hs_code_8digit: str
    confidence: float
    confidence_8_digit: float
    confidence_10_digit: float
    similar_description: Optional[str] = None


class ClassificationResponse(BaseModel):
    """Response model for classification"""
    classification_id: int
    requires_selection: bool
    predicted_hs_code: Optional[str] = None
    confidence_8_digit: Optional[float] = None
    confidence_10_digit: Optional[float] = None
    options: Optional[List[HSCodePrediction]] = None
    enhanced_description: Optional[str] = None
    enhancement_quality: Optional[int] = None
    processing_time_ms: int


class FeedbackRequest(BaseModel):
    """Request model for user feedback"""
    classification_id: int
    selected_hs_code: str = Field(..., min_length=8, max_length=10)


class FeedbackResponse(BaseModel):
    """Response model for feedback submission"""
    status: str
    message: str


class BatchJobResponse(BaseModel):
    """Response model for batch job creation"""
    batch_id: str
    status: str
    total_items: int
    message: str


class BatchStatusResponse(BaseModel):
    """Response model for batch job status"""
    batch_id: str
    status: str
    total_items: int
    processed_items: int
    progress_percent: float
    results: Optional[List[dict]] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    qdrant_connected: bool
    postgres_connected: bool
    openai_configured: bool