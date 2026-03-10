from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from typing import List
import pandas as pd
import io
from sqlalchemy import text
from app.models import (
    ClassificationRequest,
    ClassificationResponse,
    FeedbackRequest,
    FeedbackResponse,
    BatchJobResponse,
    BatchStatusResponse,
    HealthResponse,
)
from app.services.classification import classify_item, validate_hs_code
from app.services.embedding import generate_embedding, prepare_text_for_embedding
from app.services.qdrant_service import (
    insert_correction,
    test_connection as test_qdrant,
)
from app.database import (
    get_db,
    store_classification,
    store_feedback,
    check_product_memory,
    save_to_product_memory,
    create_batch_job,
    update_batch_progress,
    complete_batch_job,
    get_batch_status,
    test_connection as test_postgres,
)
from app.services.embedding import test_openai_connection

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        qdrant_connected=test_qdrant(),
        postgres_connected=test_postgres(),
        openai_configured=test_openai_connection(),
    )


@router.post("/classify/single", response_model=ClassificationResponse)
async def classify_single_item(request: ClassificationRequest):
    """
    Classify a single item

    Args:
        request: Classification request with description and country

    Returns:
        Classification response with predictions or options
    """
    try:
        # Check product memory first
        with get_db() as db:
            cached = check_product_memory(db, request.description, request.country)

            if cached:
                # We've seen this exact product before
                return ClassificationResponse(
                    classification_id=0,  # Not stored again
                    requires_selection=False,
                    predicted_hs_code=cached["hs_code"],
                    confidence_8_digit=cached["confidence"],
                    confidence_10_digit=cached["confidence"],
                    options=None,
                    enhanced_description=request.description,
                    enhancement_quality=10,
                    processing_time_ms=5,
                )

        # Classify the item
        result = classify_item(request.description, request.country)

        if not result["success"]:
            raise HTTPException(status_code=500, detail=result["error"])

        # Store classification in database
        with get_db() as db:
            classification_id = store_classification(
                db=db,
                input_description=request.description,
                enhanced_description=result["enhanced_description"],
                enhancement_quality=result["enhancement_quality"],
                country=request.country,
                predicted_hs_code=result["top_prediction"].hs_code,
                confidence_8=result["top_prediction"].confidence_8_digit,
                confidence_10=result["top_prediction"].confidence_10_digit,
                processing_time_ms=result["processing_time_ms"],
                requires_selection=result["requires_selection"],
            )

        # Build response
        if result["requires_selection"]:
            # Low confidence - return top 3 options
            return ClassificationResponse(
                classification_id=classification_id,
                requires_selection=True,
                predicted_hs_code=None,
                confidence_8_digit=None,
                confidence_10_digit=None,
                options=result["predictions"],
                enhanced_description=result["enhanced_description"],
                enhancement_quality=result["enhancement_quality"],
                processing_time_ms=result["processing_time_ms"],
            )
        else:
            # High confidence - return prediction
            return ClassificationResponse(
                classification_id=classification_id,
                requires_selection=False,
                predicted_hs_code=result["top_prediction"].hs_code,
                confidence_8_digit=result["top_prediction"].confidence_8_digit,
                confidence_10_digit=result["top_prediction"].confidence_10_digit,
                options=None,
                enhanced_description=result["enhanced_description"],
                enhancement_quality=result["enhancement_quality"],
                processing_time_ms=result["processing_time_ms"],
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(request: FeedbackRequest):
    """
    Submit user feedback for low-confidence classification

    Args:
        request: Feedback with classification_id and selected HS code

    Returns:
        Status response
    """
    try:
        # Validate HS code
        if not validate_hs_code(request.selected_hs_code):
            raise HTTPException(status_code=400, detail="Invalid HS code format")

        with get_db() as db:
            # Get the original classification to retrieve description
            result = db.execute(
                text(
                    "SELECT input_description, enhanced_description, country FROM classifications WHERE id = :id"
                ),
                {"id": request.classification_id},
            )
            row = result.fetchone()

            if not row:
                raise HTTPException(status_code=404, detail="Classification not found")

            input_desc, enhanced_desc, country = row

            # Store feedback
            store_feedback(
                db=db,
                classification_id=request.classification_id,
                shown_options=[],  # We can fetch this if needed
                selected_code=request.selected_hs_code,
            )

            # Save to product memory
            save_to_product_memory(
                db=db,
                description=input_desc,
                country=country,
                hs_code=request.selected_hs_code,
                confidence=95.0,  # User-confirmed
            )

            # Add to corrections collection in Qdrant
            text_for_embedding = prepare_text_for_embedding(enhanced_desc, country)
            embedding = generate_embedding(text_for_embedding)

            insert_correction(
                description=enhanced_desc,
                hs_code=request.selected_hs_code,
                country=country,
                embedding=embedding,
                confidence=95.0,
            )

        return FeedbackResponse(
            status="success", message="Feedback recorded and system updated"
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Feedback submission failed: {str(e)}"
        )


async def process_batch_async(batch_id: str, df: pd.DataFrame):
    """Background task to process batch"""
    results = []

    with get_db() as db:
        for idx, row in df.iterrows():
            try:
                description = str(row.get("Item Description", ""))
                country = str(row.get("Item Country Of Origin", "CN"))[:2]

                # Classify
                result = classify_item(description, country)

                if result["success"]:
                    results.append(
                        {
                            "row": idx,
                            "description": description,
                            "country": country,
                            "predicted_hs_code": result["top_prediction"].hs_code,
                            "confidence_8_digit": result[
                                "top_prediction"
                            ].confidence_8_digit,
                            "confidence_10_digit": result[
                                "top_prediction"
                            ].confidence_10_digit,
                            "requires_selection": result["requires_selection"],
                        }
                    )
                else:
                    results.append(
                        {
                            "row": idx,
                            "description": description,
                            "country": country,
                            "error": result.get("error", "Unknown error"),
                        }
                    )

                # Update progress
                update_batch_progress(db, batch_id, idx + 1)

            except Exception as e:
                results.append({"row": idx, "error": str(e)})

        # Mark as completed
        complete_batch_job(db, batch_id, results)


@router.post("/classify/batch", response_model=BatchJobResponse)
async def classify_batch(
    background_tasks: BackgroundTasks, file: UploadFile = File(...)
):
    """
    Classify multiple items from CSV/Excel file

    Args:
        file: CSV or Excel file with Item Description and Item Country Of Origin columns

    Returns:
        Batch job ID and status
    """
    try:
        # Read file
        contents = await file.read()

        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="File must be CSV or Excel")

        # Validate columns
        if "Item Description" not in df.columns:
            raise HTTPException(
                status_code=400, detail="Missing 'Item Description' column"
            )

        # Create batch job
        with get_db() as db:
            batch_id = create_batch_job(db, file.filename, len(df))

        # Process in background
        background_tasks.add_task(process_batch_async, batch_id, df)

        return BatchJobResponse(
            batch_id=batch_id,
            status="processing",
            total_items=len(df),
            message=f"Batch job created successfully. Processing {len(df)} items.",
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch upload failed: {str(e)}")


@router.get("/status/{batch_id}", response_model=BatchStatusResponse)
async def get_batch_job_status(batch_id: str):
    """
    Get status of a batch job

    Args:
        batch_id: Batch job ID

    Returns:
        Batch job status and results if completed
    """
    with get_db() as db:
        status = get_batch_status(db, batch_id)

        if not status:
            raise HTTPException(status_code=404, detail="Batch job not found")

        progress = (
            (status["processed_items"] / status["total_items"] * 100)
            if status["total_items"] > 0
            else 0
        )

        return BatchStatusResponse(
            batch_id=status["batch_id"],
            status=status["status"],
            total_items=status["total_items"],
            processed_items=status["processed_items"],
            progress_percent=round(progress, 2),
            results=status["results"],
            created_at=status["created_at"],
            completed_at=status["completed_at"],
        )
