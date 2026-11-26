
# System Architecture — Smart Job Matcher

## 1. Request Flow Overview

```mermaid
flowchart TD
    A[Frontend: Upload CV + Optional Filters] --> B[FastAPI: Validation Layer]
    B --> C[Parser: Extract & Clean Text]
    C --> D[Embedder: Dense + Sparse Vectors]
    D --> E[Qdrant: Hybrid Search]
    E --> F[Gemini API: CV + Top-K Jobs +Prompt]
    F --> G[Structured JSON Output]
    G --> H[FastAPI: Response Validation]
    H --> I[Frontend: Render Results]
```

## 2. Project Structure

```text
smart-job-matcher/
│
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── parser.py
│   ├── embedder.py
│   ├── vector_store.py
│   └── analyzer.py
    └── logger.py
│
├── tests/
│   ├── __init__.py
│   ├── test_parser.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   ├── test_analyzer.py
│   └── test_api.py
│
├── .env
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## 3. API Contract

### POST /match

**Input:**
- CV file (PDF)
- Optional filters:
  - `is_remote`
  - `job_category`

**Output:**

```json
{
  "matches": [
    {
      "job_id": "string",
      "job_title": "string",
      "matched_skills": [],
      "gap_skills": [],
      "recommendations": []
    }
  ]
}
```

## 4. Core Components

| Component | Responsibility |
|---|---|
| `main.py` | FastAPI application and endpoints |
| `config.py` | Environment variables and configuration |
| `schemas.py` | Pydantic input/output schemas |
| `parser.py` | CV extraction and text cleaning |
| `embeddings.py` | Dense and sparse embeddings |
| `vector_store.py` | Qdrant filtering and hybrid retrieval |
| `analyzer.py` | Gemini-based CV/job analysis |

## 5. Testing & Deployment

- **Testing:** pytest (unit and integration tests).
- **LLM Evaluation:** Separate quality evaluation.
- **Containerization:** Docker.
- **Orchestration:** Docker Compose.
- **Vector Database:** Qdrant.
- **API:** FastAPI.
