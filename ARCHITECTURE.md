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
