"""
Initialize PostgreSQL database and Qdrant collections
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import init_database, test_connection as test_db
from app.services.qdrant_service import init_collections, test_connection as test_qdrant


def main():
    """Initialize all databases"""
    print("="*60)
    print("DATABASE INITIALIZATION")
    print("="*60)
    
    # Test PostgreSQL connection
    print("\n1. Testing PostgreSQL connection...")
    if not test_db():
        print("PostgreSQL connection failed!")
        print("Make sure PostgreSQL is running: docker-compose up -d postgres")
        return False
    print("PostgreSQL connected")
    
    # Initialize PostgreSQL tables
    print("\n2. Creating PostgreSQL tables...")
    try:
        init_database()
        print("PostgreSQL tables created")
    except Exception as e:
        print(f"Failed to create tables: {e}")
        return False
    
    # Test Qdrant connection
    print("\n3. Testing Qdrant connection...")
    if not test_qdrant():
        print("Qdrant connection failed!")
        print("Make sure Qdrant is running: docker-compose up -d qdrant")
        return False
    print("Qdrant connected")
    
    # Initialize Qdrant collections
    print("\n4. Creating Qdrant collections...")
    try:
        init_collections()
        print("Qdrant collections created")
    except Exception as e:
        print(f"Failed to create collections: {e}")
        return False
    
    print("\n" + "="*60)
    print("INITIALIZATION COMPLETE")
    print("="*60)
    print("\nNext steps:")
    print("1. Copy your .env.example to .env and add your OpenAI API key")
    print("2. Run: python scripts/ingest_data.py data/your_file.xlsx")
    print("3. Start API: python -m app.main")
    print("4. Start Streamlit UI: streamlit run streamlit_app/app.py")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)