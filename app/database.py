from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
from typing import Dict, List, Optional, Any
import json
from datetime import datetime
import uuid

from app.config import get_settings

settings = get_settings()

# Create SQLAlchemy engine
engine = create_engine(settings.database_url, pool_pre_ping=True, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_database():
    """Initialize database tables"""
    with engine.connect() as conn:
        # Classifications table
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS classifications (
                id SERIAL PRIMARY KEY,
                input_description TEXT NOT NULL,
                enhanced_description TEXT,
                enhancement_quality INTEGER,
                country VARCHAR(2),
                predicted_hs_code VARCHAR(10),
                confidence_8_digit FLOAT,
                confidence_10_digit FLOAT,
                user_selected_code VARCHAR(10),
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                feedback_timestamp TIMESTAMP,
                processing_time_ms INTEGER,
                requires_selection BOOLEAN DEFAULT FALSE
            )
        """))
        
        # User feedback table
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS user_feedback (
                id SERIAL PRIMARY KEY,
                classification_id INTEGER REFERENCES classifications(id),
                shown_options JSONB,
                selected_code VARCHAR(10),
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))
        
        # Batch jobs table
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS batch_jobs (
                id VARCHAR(36) PRIMARY KEY,
                filename VARCHAR(255),
                total_items INTEGER,
                processed_items INTEGER DEFAULT 0,
                status VARCHAR(20) DEFAULT 'processing',
                results JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                completed_at TIMESTAMP
            )
        """))
        
        # Product memory for SKU-level caching
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS product_memory (
                description_hash VARCHAR(64) PRIMARY KEY,
                original_description TEXT,
                country VARCHAR(2),
                confirmed_hs_code VARCHAR(10),
                confidence FLOAT,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))
        
        # Metrics table
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS metrics (
                id SERIAL PRIMARY KEY,
                date DATE DEFAULT CURRENT_DATE,
                total_classifications INTEGER DEFAULT 0,
                avg_confidence_8_digit FLOAT,
                avg_confidence_10_digit FLOAT,
                corrections_made INTEGER DEFAULT 0,
                unique_hs_codes INTEGER DEFAULT 0
            )
        """))
        
        conn.commit()
        print("Database tables initialized successfully")


@contextmanager
def get_db() -> Session:
    """Get database session context manager"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def store_classification(
    db: Session,
    input_description: str,
    enhanced_description: str,
    enhancement_quality: int,
    country: str,
    predicted_hs_code: str,
    confidence_8: float,
    confidence_10: float,
    processing_time_ms: int,
    requires_selection: bool
) -> int:
    """Store classification result in database"""
    result = db.execute(
        text("""
            INSERT INTO classifications 
            (input_description, enhanced_description, enhancement_quality, country, 
             predicted_hs_code, confidence_8_digit, confidence_10_digit, 
             processing_time_ms, requires_selection)
            VALUES (:desc, :enhanced, :quality, :country, :code, :conf8, :conf10, :time, :req_sel)
            RETURNING id
        """),
        {
            "desc": input_description,
            "enhanced": enhanced_description,
            "quality": enhancement_quality,
            "country": country,
            "code": predicted_hs_code,
            "conf8": confidence_8,
            "conf10": confidence_10,
            "time": processing_time_ms,
            "req_sel": requires_selection
        }
    )
    db.commit()
    return result.scalar()


def store_feedback(
    db: Session,
    classification_id: int,
    shown_options: List[Dict],
    selected_code: str
) -> None:
    """Store user feedback"""
    # Update classifications table
    db.execute(
        text("""
            UPDATE classifications 
            SET user_selected_code = :code, feedback_timestamp = CURRENT_TIMESTAMP
            WHERE id = :id
        """),
        {"code": selected_code, "id": classification_id}
    )
    
    # Insert into feedback table
    db.execute(
        text("""
            INSERT INTO user_feedback 
            (classification_id, shown_options, selected_code, timestamp)
            VALUES (:id, :options, :code, CURRENT_TIMESTAMP)
        """),
        {
            "id": classification_id,
            "options": json.dumps(shown_options),
            "code": selected_code
        }
    )
    db.commit()


def check_product_memory(db: Session, description: str, country: str) -> Optional[Dict]:
    """Check if we've seen this exact product before"""
    import hashlib
    desc_hash = hashlib.sha256(f"{description.lower()}_{country}".encode()).hexdigest()
    
    result = db.execute(
        text("""
            SELECT confirmed_hs_code, confidence 
            FROM product_memory 
            WHERE description_hash = :hash
        """),
        {"hash": desc_hash}
    )
    row = result.fetchone()
    if row:
        return {"hs_code": row[0], "confidence": row[1]}
    return None


def save_to_product_memory(
    db: Session,
    description: str,
    country: str,
    hs_code: str,
    confidence: float
) -> None:
    """Save confirmed classification to product memory"""
    import hashlib
    desc_hash = hashlib.sha256(f"{description.lower()}_{country}".encode()).hexdigest()
    
    db.execute(
        text("""
            INSERT INTO product_memory 
            (description_hash, original_description, country, confirmed_hs_code, confidence, last_updated)
            VALUES (:hash, :desc, :country, :code, :conf, CURRENT_TIMESTAMP)
            ON CONFLICT (description_hash) 
            DO UPDATE SET 
                confirmed_hs_code = :code,
                confidence = :conf,
                last_updated = CURRENT_TIMESTAMP
        """),
        {
            "hash": desc_hash,
            "desc": description,
            "country": country,
            "code": hs_code,
            "conf": confidence
        }
    )
    db.commit()


def create_batch_job(db: Session, filename: str, total_items: int) -> str:
    """Create a new batch job"""
    batch_id = str(uuid.uuid4())
    db.execute(
        text("""
            INSERT INTO batch_jobs (id, filename, total_items, status, created_at)
            VALUES (:id, :filename, :total, 'processing', CURRENT_TIMESTAMP)
        """),
        {"id": batch_id, "filename": filename, "total": total_items}
    )
    db.commit()
    return batch_id


def update_batch_progress(db: Session, batch_id: str, processed_items: int) -> None:
    """Update batch job progress"""
    db.execute(
        text("""
            UPDATE batch_jobs 
            SET processed_items = :processed
            WHERE id = :id
        """),
        {"processed": processed_items, "id": batch_id}
    )
    db.commit()


def complete_batch_job(db: Session, batch_id: str, results: List[Dict]) -> None:
    """Mark batch job as completed"""
    db.execute(
        text("""
            UPDATE batch_jobs 
            SET status = 'completed', 
                results = :results,
                completed_at = CURRENT_TIMESTAMP
            WHERE id = :id
        """),
        {"results": json.dumps(results), "id": batch_id}
    )
    db.commit()


def get_batch_status(db: Session, batch_id: str) -> Optional[Dict]:
    """Get batch job status"""
    result = db.execute(
        text("""
            SELECT id, status, total_items, processed_items, results, created_at, completed_at
            FROM batch_jobs
            WHERE id = :id
        """),
        {"id": batch_id}
    )
    row = result.fetchone()
    if row:
        return {
            "batch_id": row[0],
            "status": row[1],
            "total_items": row[2],
            "processed_items": row[3],
            "results": json.loads(row[4]) if row[4] else None,
            "created_at": row[5],
            "completed_at": row[6]
        }
    return None


def test_connection() -> bool:
    """Test database connection"""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        print(f" Database connection failed: {e}")
        return False