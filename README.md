# HS Code Classification System

AI-powered goods classification system using RAG (Retrieval Augmented Generation) for accurate HS code assignment based on item descriptions.

## Features

- **RAG-Based Classification**: Works with sparse training data (even single examples per HS code)
- **Description Enhancement**: Automatically improves incomplete descriptions - Currently commented out in code as it takes alot of time for ingestion.
- **Confidence-Based Feedback**: Shows top 3 options when confidence is low
- **Learning System**: Improves from user corrections
- **Batch Processing**: Handle CSV/Excel files with thousands of items
- **Product Memory**: Caches confirmed classifications for instant lookup


## Prerequisites

- Python 3.13+
- Docker & Docker Compose
- OpenAI API Key
- 4GB+ RAM

## Quick Start

### 1. Clone and Setup

```bash
# Navigate to project directory
cd hs-classifier

# Install Poetry (if not installed)
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install
```

### 2. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env and add your OpenAI API key
nano .env  # or your preferred editor
```

Required configuration in `.env`:
```env
OPENAI_API_KEY=sk-your-api-key-here
DATABASE_URL=postgresql://hsuser:hspassword@localhost:5432/hsdb
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

### 3. Start Databases

```bash
# Start PostgreSQL, pgAdmin, and Qdrant
docker-compose up -d

# Verify services are running
docker-compose ps
```

Services will be available at:
- PostgreSQL: `localhost:5432`
- pgAdmin: `http://localhost:5050` (admin@admin.com / admin)
- Qdrant: `localhost:6333`
- Qdrant Dashboard: `http://localhost:6333/dashboard`

### 4. Initialize Databases

```bash
# Activate Poetry environment
poetry shell

# Initialize database tables and collections
python scripts/init_db.py
```

Expected output:
```
============================================================
DATABASE INITIALIZATION
============================================================

1. Testing PostgreSQL connection...
✅ PostgreSQL connected

2. Creating PostgreSQL tables...
✅ PostgreSQL tables created

3. Testing Qdrant connection...
✅ Qdrant connected

4. Creating Qdrant collections...
✅ Qdrant collections created

============================================================
INITIALIZATION COMPLETE
============================================================
```

### 5. Ingest Training Data

```bash
# Copy your Excel file to the data directory
cp /path/to/your/aidump_80_.xlsx data/

# Ingest data (for testing, start with 1000 rows)
python scripts/ingest_data.py data/aidump_80_.xlsx --max-rows 1000

# For full dataset (11,758 rows)
python scripts/ingest_data.py data/aidump_80_.xlsx
```

Expected output:
```
Loading data from: data/aidump_80_.xlsx
Loaded 11758 rows
Processing 11758 valid records
Progress: 100/11758 (100 success, 0 errors) - 2.5 items/sec
Progress: 200/11758 (200 success, 0 errors) - 2.7 items/sec
...
============================================================
INGESTION COMPLETE
============================================================
Success: 11758
Errors: 0
Total time: 4231.2 seconds
Average rate: 2.8 items/sec
```

### 6. Start API Server

```bash
# In a new terminal, activate Poetry environment
poetry shell

# Start FastAPI server
python -m app.main
```

API will be available at:
- API: `http://localhost:8000`
- Swagger Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/api/v1/health`

### 7. Start Streamlit UI

```bash
# In a new terminal, activate Poetry environment
poetry shell

# Install Streamlit dependencies
pip install -r streamlit_app/requirements.txt

# Start Streamlit
streamlit run streamlit_app/app.py
```

UI will open at: `http://localhost:8501`

## Usage Guide

### Single Item Classification (UI)

1. Open Streamlit UI: `http://localhost:8501`
2. Navigate to "Single Item" tab
3. Enter description (e.g., "JACKET")
4. Enter country code (e.g., "CN")
5. Click "Classify Item"

**High Confidence Result:**
```
Classification complete in 245ms
Classification Result
HS Code: 6203221000
8-Digit Confidence: 92.3%
10-Digit Confidence: 87.1%
```

**Low Confidence Result:**
```
Low confidence - Please select the correct HS code:
○ 6203221000 - Confidence: 72.1% (8-digit), 65.3% (10-digit)
  Similar: JACKET, textile outerwear garment
○ 6101902011 - Confidence: 68.4% (8-digit), 61.2% (10-digit)
  Similar: JACKET, knitted
○ 6203310000 - Confidence: 54.2% (8-digit), 48.9% (10-digit)
  Similar: JACKET, wool
```

### Batch Classification (UI)

1. Navigate to "Batch Upload" tab
2. Upload CSV or Excel file with columns:
   - `Item Description` (required)
   - `Item Country Of Origin` (optional)
3. Click "🚀 Process Batch"
4. Monitor progress and download results when complete

### API Usage (cURL)

**Single Classification:**
```bash
curl -X POST "http://localhost:8000/api/v1/classify/single" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "JACKET",
    "country": "CN"
  }'
```

**Submit Feedback:**
```bash
curl -X POST "http://localhost:8000/api/v1/feedback" \
  -H "Content-Type: application/json" \
  -d '{
    "classification_id": 123,
    "selected_hs_code": "6203221000"
  }'
```

**Batch Upload:**
```bash
curl -X POST "http://localhost:8000/api/v1/classify/batch" \
  -F "file=@data/batch_items.csv"
```

**Check Batch Status:**
```bash
curl "http://localhost:8000/api/v1/status/{batch_id}"
```

### API Usage (Python)

```python
import requests

# Single classification
response = requests.post(
    "http://localhost:8000/api/v1/classify/single",
    json={
        "description": "IRON SWORD",
        "country": "CN"
    }
)

result = response.json()
print(f"HS Code: {result['predicted_hs_code']}")
print(f"Confidence: {result['confidence_8_digit']:.1f}%")

# Batch classification
with open("data/items.csv", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/classify/batch",
        files={"file": f}
    )

batch_id = response.json()["batch_id"]
print(f"Batch ID: {batch_id}")
```

## Project Structure

```
hs-classifier/
├── app/
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration settings
│   ├── models.py            # Pydantic models
│   ├── database.py          # PostgreSQL operations
│   ├── api/
│   │   └── routes.py        # API endpoints
│   └── services/
│       ├── embedding.py     # OpenAI embeddings
│       ├── enhancement.py   # Description enhancement
│       ├── classification.py # Main classification logic
│       └── qdrant_service.py # Vector database operations
├── scripts/
│   ├── init_db.py           # Database initialization
│   └── ingest_data.py       # Data ingestion
├── streamlit_app/
│   ├── app.py               # Streamlit UI
│   └── requirements.txt     # UI dependencies
├── data/                    # Data files
├── docker-compose.yml       # Docker services
├── pyproject.toml           # Poetry dependencies
└── .env                     # Environment variables
```

## Database Schema

### PostgreSQL Tables

**classifications** - Stores all classification attempts
- `id`: Serial primary key
- `input_description`: Original description
- `enhanced_description`: AI-enhanced description
- `enhancement_quality`: Quality score (1-10)
- `country`: Country of origin
- `predicted_hs_code`: Predicted code
- `confidence_8_digit`: 8-digit confidence
- `confidence_10_digit`: 10-digit confidence
- `user_selected_code`: User correction (if any)
- `requires_selection`: Boolean flag
- `processing_time_ms`: Processing time

**user_feedback** - Stores user corrections
- `id`: Serial primary key
- `classification_id`: Reference to classification
- `shown_options`: JSON of options shown
- `selected_code`: User's selection
- `timestamp`: When feedback was given

**product_memory** - Caches confirmed classifications
- `description_hash`: SHA256 hash (primary key)
- `original_description`: Original text
- `country`: Country code
- `confirmed_hs_code`: Confirmed code
- `confidence`: Confidence score
- `last_updated`: Timestamp

**batch_jobs** - Tracks batch processing
- `id`: UUID primary key
- `filename`: Uploaded filename
- `total_items`: Total rows
- `processed_items`: Completed rows
- `status`: processing/completed
- `results`: JSON results
- `created_at`, `completed_at`: Timestamps

### Qdrant Collections

**hs_training** - Training data (11,758 vectors)
- Vector: 1536 dimensions (OpenAI text-embedding-3-small)
- Payload:
  - `description_original`
  - `description_enhanced`
  - `hs_code`, `hs_code_8digit`
  - `country`
  - `enhancement_quality`

**hs_corrections** - User-confirmed corrections (priority search)
- Vector: 1536 dimensions
- Payload:
  - `description`
  - `hs_code`, `hs_code_8digit`
  - `country`
  - `confidence`
  - `source`: "user_correction"

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `DATABASE_URL` | PostgreSQL connection | `postgresql://hsuser:hspassword@localhost:5432/hsdb` |
| `QDRANT_HOST` | Qdrant host | `localhost` |
| `QDRANT_PORT` | Qdrant port | `6333` |
| `CONFIDENCE_THRESHOLD` | Threshold for auto-acceptance | `80.0` |
| `TOP_K_RESULTS` | Number of similar items to retrieve | `10` |
| `ENHANCEMENT_MIN_LENGTH` | Min length before enhancement | `15` |

### Tuning Classification

Edit `app/config.py`:

```python
# Higher threshold = more user reviews, higher accuracy
confidence_threshold: float = 85.0  # Default: 80.0

# More results = better accuracy, slower
top_k_results: int = 15  # Default: 10
```

## Troubleshooting

### Database Connection Errors

```bash
# Check if containers are running
docker-compose ps

# View logs
docker-compose logs postgres
docker-compose logs qdrant

# Restart services
docker-compose restart
```

### OpenAI Rate Limits

If you hit rate limits during ingestion:

```python
# In app/services/embedding.py, adjust retry settings:
@retry(
    stop=stop_after_attempt(5),  # Increase attempts
    wait=wait_exponential(multiplier=2, min=4, max=60)  # Longer waits
)
```

### Ingestion Too Slow

```bash
# Process in smaller batches
python scripts/ingest_data.py data/aidump_80_.xlsx --max-rows 1000

# Run multiple times with different row ranges
# Or increase OpenAI API tier for higher rate limits
```

### Low Classification Accuracy

1. Check data quality:
```sql
SELECT enhancement_quality, COUNT(*) 
FROM classifications 
GROUP BY enhancement_quality;
```

2. Review low-quality descriptions:
```sql
SELECT input_description, enhanced_description, enhancement_quality
FROM classifications 
WHERE enhancement_quality < 4
LIMIT 20;
```

3. Add more user corrections via feedback

## Performance Metrics

### Expected Accuracy (Phase 1)

| HS Code Frequency | 8-Digit Accuracy | 10-Digit Accuracy |
|-------------------|------------------|-------------------|
| High (>100 examples) | 90-95% | 80-85% |
| Medium (10-100) | 85-90% | 70-80% |
| Low (<10) | 70-80% | 60-70% |
| Singleton (1) | 60-70% | 50-60% |

### Processing Speed

- Single item: <200ms
- Batch (1000 items): ~60 seconds
- Data ingestion: ~2-3 items/second

## Security Notes

- **Production**: Change default PostgreSQL credentials
- **API Keys**: Never commit `.env` file
- **CORS**: Configure `allow_origins` in `app/main.py` for production
- **Rate Limiting**: Add rate limiting middleware for production

## Next Steps (Phase 2)

- [ ] Fine-tune model on user corrections
- [ ] Add multi-language support
- [ ] Implement active learning pipeline
- [ ] Add analytics dashboard
- [ ] Deploy with Kubernetes
- [ ] Add authentication/authorization

## Support

For issues or questions:
1. Check logs: `docker-compose logs`
2. Review API docs: `http://localhost:8000/docs`
3. Test connectivity: `http://localhost:8000/api/v1/health`

## License

Proprietary - All rights reserved