"""
Quick setup verification script
Run this after installation to verify everything is configured correctly
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def check_env_file():
    """Check if .env file exists and has required variables"""
    env_path = Path(__file__).parent.parent / ".env"
    
    if not env_path.exists():
        print(" .env file not found")
        print("   Run: cp .env.example .env")
        print("   Then edit .env and add your OpenAI API key")
        return False
    
    print(".env file exists")
    
    # Check for OpenAI key
    with open(env_path) as f:
        content = f.read()
        if "your-openai-api-key-here" in content:
            print(" OpenAI API key not configured")
            print("   Edit .env and replace 'your-openai-api-key-here' with your actual key")
            return False
    
    print("OpenAI API key configured")
    return True


def check_docker_services():
    """Check if Docker services are running"""
    import subprocess
    
    try:
        result = subprocess.run(
            ["docker-compose", "ps"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent
        )
        
        if "hs-postgres" in result.stdout and "Up" in result.stdout:
            print("PostgreSQL is running")
        else:
            print(" PostgreSQL is not running")
            print("   Run: docker-compose up -d")
            return False
        
        if "hs-qdrant" in result.stdout and "Up" in result.stdout:
            print("Qdrant is running")
        else:
            print(" Qdrant is not running")
            print("   Run: docker-compose up -d")
            return False
        
        return True
    
    except FileNotFoundError:
        print(" docker-compose not found")
        print("   Install Docker Desktop: https://www.docker.com/products/docker-desktop")
        return False


def check_database_connection():
    """Check database connections"""
    try:
        from app.database import test_connection as test_postgres
        from app.services.qdrant_service import test_connection as test_qdrant
        
        if test_postgres():
            print("PostgreSQL connection successful")
        else:
            print(" PostgreSQL connection failed")
            return False
        
        if test_qdrant():
            print("Qdrant connection successful")
        else:
            print(" Qdrant connection failed")
            return False
        
        return True
    
    except Exception as e:
        print(f" Connection test failed: {e}")
        return False


def check_database_initialized():
    """Check if databases are initialized"""
    try:
        from app.database import engine
        from sqlalchemy import text
        
        with engine.connect() as conn:
            result = conn.execute(text(
                "SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'classifications')"
            ))
            if result.scalar():
                print("PostgreSQL tables initialized")
            else:
                print(" PostgreSQL tables not initialized")
                print("   Run: python scripts/init_db.py")
                return False
        
        from app.services.qdrant_service import client, get_settings
        settings = get_settings()
        
        collections = client.get_collections()
        collection_names = [c.name for c in collections.collections]
        
        if settings.qdrant_collection_training in collection_names:
            print("Qdrant collections initialized")
        else:
            print(" Qdrant collections not initialized")
            print("   Run: python scripts/init_db.py")
            return False
        
        return True
    
    except Exception as e:
        print(f" Initialization check failed: {e}")
        return False


def check_data_ingested():
    """Check if training data has been ingested"""
    try:
        from app.services.qdrant_service import get_collection_stats, get_settings
        
        stats = get_collection_stats()
        settings = get_settings()
        
        training_count = stats.get(settings.qdrant_collection_training, {}).get("vectors_count", 0)
        
        if training_count > 0:
            print(f"Training data ingested ({training_count} vectors)")
        else:
            print(" No training data ingested")
            print("   Run: python scripts/ingest_data.py data/your_file.xlsx")
            return False
        
        return True
    
    except Exception as e:
        print(f" Data check failed: {e}")
        return False


def main():
    """Run all checks"""
    print("="*60)
    print("HS CODE CLASSIFIER - SETUP VERIFICATION")
    print("="*60)
    
    checks = [
        ("Environment Configuration", check_env_file),
        ("Docker Services", check_docker_services),
        ("Database Connections", check_database_connection),
        ("Database Initialization", check_database_initialized),
        ("Training Data", check_data_ingested)
    ]
    
    results = []
    
    for name, check_func in checks:
        print(f"\n{name}:")
        print("-" * 40)
        try:
            result = check_func()
            results.append(result)
        except Exception as e:
            print(f" Check failed with error: {e}")
            results.append(False)
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Checks passed: {passed}/{total}")
    
    if all(results):
        print("\n All checks passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Start API: python -m app.main")
        print("2. Start UI: streamlit run streamlit_app/app.py")
        print("3. Visit: http://localhost:8501")
    else:
        print("\n  Some checks failed. Please fix the issues above.")
        print("\nSetup steps:")
        print("1. cp .env.example .env (and configure OpenAI key)")
        print("2. docker-compose up -d")
        print("3. poetry install")
        print("4. poetry shell")
        print("5. python scripts/init_db.py")
        print("6. python scripts/ingest_data.py data/your_file.xlsx")


if __name__ == "__main__":
    main()