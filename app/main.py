from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn

from app.api.routes import router
from app.database import init_database, test_connection as test_db
from app.services.qdrant_service import init_collections, test_connection as test_qdrant
from app.config import get_settings

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    print("Starting HS Code Classification API...")
    
    # Test connections
    print("Testing database connections...")
    db_ok = test_db()
    qdrant_ok = test_qdrant()
    
    if not db_ok:
        print("PostgreSQL connection failed - some features may not work")
    else:
        print("PostgreSQL connected")
        # Initialize database tables
        init_database()
    
    if not qdrant_ok:
        print("Qdrant connection failed - classification will not work")
    else:
        print("Qdrant connected")
        # Initialize collections
        init_collections()
    
    print("Startup complete!")
    
    yield
    
    # Shutdown (if needed in the future)
    print("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="HS Code Classification API",
    description="AI-powered HS code classification system using RAG",
    version="0.1.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1", tags=["classification"])


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "HS Code Classification API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )