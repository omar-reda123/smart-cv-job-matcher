# 🎯 CvJobMatching

**Hybrid Vector Retrieval (`Jina V2 + BM25 + RRF`) paired with On-Demand Structured LLM Gap Analysis (`Gemini API + Pydantic`).**

CvJobMatching helps job seekers evaluate how well their CV aligns with target job postings before applying. Rather than relying solely on keyword matching or open-ended LLM prompts, the system combines sub-500ms hybrid vector search on **Qdrant Cloud** with an on-demand, schema-enforced **Gemini** recruiter audit that surfaces concrete skill gaps and actionable CV edits.

---

## 🔄 End-to-End Request Flow

```mermaid
flowchart TD
    A[User Uploads PDF CV] --> B[PDFParser: PyMuPDF + PII Stripping ~22ms]
    B --> C{Dual Encoding via fastembed ONNX}
    C -->|768-dim Dense Vector| D[Jina Embeddings V2 - 8192 tokens]
    C -->|Lexical Sparse Vector| E[Qdrant BM25 + IDF]
    D --> F[Qdrant Cloud Hybrid Search + RRF Fusion]
    E --> F
    F -->|Top-K Ranked Jobs < 500ms| G[Streamlit Interactive UI]
    G -->|User Clicks 'Analyze Fit' On-Demand| H[JobAnalyzer: Gemini 3.5 Flash-Lite]
    H -->|Pydantic JSON Schema, temp=0.2| I[Fit Score, Domain Filter, Gaps & Tailoring Tips]
```

1. **CV Ingestion & Privacy Sanitization (`src/parser.py`):** Extracts text from text-based PDFs via **PyMuPDF** (`~22 ms`) and strips Personally Identifiable Information (emails, phone numbers, social/portfolio URLs) before embedding or calling external APIs.
2. **Dual Vector Encoding (`src/embedder.py`):** Encodes the sanitized CV locally on CPU using **`fastembed`** (ONNX Runtime) into two representations:
   - **Dense Vector:** `jinaai/jina-embeddings-v2-base-en` (`768` dimensions, `8192`-token context window).
   - **Sparse Vector:** `Qdrant/bm25` with Inverse Document Frequency (`Modifier.IDF`).
3. **Hybrid Retrieval & Rank Fusion (`src/vector_storer.py`):** Runs concurrent dense and sparse prefetch queries against **Qdrant Cloud** and merges ranked lists via **Reciprocal Rank Fusion (RRF)** in under `500 ms`.
4. **Interactive Candidate Shortlist (`app.py`):** Renders ranked matches with RRF scores, required skills, and full job descriptions in **Streamlit**, caching heavy embedding models across reruns with `@st.cache_resource`.
5. **On-Demand LLM Gap Analysis (`src/analyzer.py`):** Triggered only when inspecting a specific role. Sends the sanitized CV and target job posting to **`gemini-3.5-flash-lite`** (`temperature=0.2`) enforced by a **Pydantic** response schema (`JobAnalysis`) to output:
   - `is_relevant` (`bool`): Domain-level guardrail to flag unrelated roles.
   - `fit_score` (`0–100`): Quantitative match score grounded in explicit CV evidence.
   - `match_reasons`: Evidence-backed strengths aligned with the posting.
   - `missing_skills`: Explicit technical or domain gaps.
   - `cv_tailoring_tips`: 2–3 concrete edits to tailor the CV for that role.

---

## 🧠 Architecture & Engineering Decisions
| Decision | Choice Made | Why & Trade-off Considered |
| :--- | :--- | :--- |
| **Retrieval Strategy** | **Hybrid Search (Dense + BM25 + RRF)** | Semantic search captures synonyms (`Backend` ↔ `Server-side`) but can miss exact stack acronyms (`RTOS`, `C++`), whereas BM25 captures exact lexical tokens. RRF fuses both ranked lists without fragile score normalization. |
| **Context Window & Chunking** | **`jina-embeddings-v2-base-en` (8192 tokens, No Chunking)** | Splitting a CV into chunks separates candidate skills from project context. An 8192-token window embeds the entire CV and full job description as single coherent vectors. |
| **Embedding Runtime** | **`fastembed` (ONNX CPU)** | Avoids multi-gigabyte PyTorch/CUDA dependencies, keeping container images lean while maintaining fast CPU inference. |
| **LLM Execution Pattern** | **On-Demand + Pydantic Structured Outputs** | Running an LLM across all Top-K hits adds latency and token cost. Triggering `gemini-3.5-flash-lite` on demand keeps retrieval `< 500 ms`, while Pydantic enforces a typed JSON schema (`JobAnalysis`). |
| **Domain Guardrail** | **`is_relevant: bool` Filter** | Because the curated dataset contains 853 roles spanning diverse domains (engineering, healthcare, admin), top-K retrieval can surface cross-domain false positives. The LLM acts as a second-stage judge to flag domain mismatches. |
| **Data Idempotency & Caching** | **`uuid5` Point IDs + Local Model Cache** | Deterministic UUIDs prevent duplicate vectors across re-runs of `ingest_jobs.py`. Mounting `.cache/fastembed` with `HF_HUB_OFFLINE=1` avoids repeated model downloads inside Docker. |

---

## 📊 Evaluation & Latency Benchmarks

Retrieval quality was benchmarked using `scripts/evaluate.py` on a **50-query test set** built from held-out job descriptions with **job titles masked out** to reduce trivial lexical leakage and test true semantic and skill matching:

| Retrieval Mode | Recall@5 | MRR@5 | End-to-End Search Latency |
| :--- | :---: | :---: | :---: |
| **Dense Only** (`jina-embeddings-v2-base-en`) | 98.0% | 0.9147 | < 500 ms |
| **Hybrid Search** (`Jina V2 + BM25 + RRF`) | **100.0%** | **0.9900** | **< 500 ms** |

- **MRR@5 improvement (`0.9147` → `0.9900`):** Combining BM25 with RRF placed the ground-truth target role at **Rank #1 in 99% of test queries**.
- **PDF Parsing Overhead:** `~22 ms` per CV via PyMuPDF including regex-based PII redaction.

---

## 🛠️ Tech Stack

- **Language & Package Manager:** Python 3.12, `uv`
- **Vector Database:** Qdrant Cloud (`qdrant-client`, Named Dense + Sparse Vectors, RRF)
- **Embeddings:** `fastembed` (`jinaai/jina-embeddings-v2-base-en`, `Qdrant/bm25`)
- **LLM & Schema Validation:** `google-genai` (`gemini-3.5-flash-lite`), `Pydantic v2`
- **PDF Processing & Data Prep:** `PyMuPDF` (`fitz`), `pandas`, Hugging Face `datasets`
- **Frontend UI:** `Streamlit`
- **Testing & Containerization:** `pytest`, `Docker`

---

## 📂 Project Structure

```text
cvjobmatching/
├── app.py                   # Streamlit web UI with cached engines & session state
├── ARCHITECTURE.md          # Detailed system architecture and design notes
├── data/
│   └── jobs.json            # Cleaned dataset of 853 job postings
├── scripts/
│   ├── fetch_hf_jobs.py     # Dataset download, cleaning & JSON export
│   ├── ingest_jobs.py       # Batch embedding & upsert pipeline to Qdrant Cloud
│   └── evaluate.py          # Offline retrieval benchmark (Dense vs. Hybrid MRR/Recall)
├── src/
│   ├── config.py            # Pydantic Settings & SecretStr API key management
│   ├── schemas.py           # JobDocument contract with deterministic uuid5 IDs
│   ├── parser.py            # PyMuPDF text extraction & PII stripping
│   ├── embedder.py          # Dense (Jina V2) + Sparse (BM25) encoder via fastembed
│   ├── vector_storer.py     # Qdrant Cloud collection setup, batch upsert & RRF search
│   ├── matcher.py           # End-to-end retrieval pipeline (PDF -> Hybrid Matches)
│   ├── analyzer.py          # Gemini API structured gap analysis & relevance judge
│   └── logger.py            # Structured application logging
├── tests/
│   ├── test_analyzer.py     # Unit tests for Gemini gap analysis & schema validation
│   ├── test_api.py          # API & integration checks
│   ├── test_embeddings.py   # Dense & sparse vector generation tests
│   ├── test_parser.py       # PDF extraction & PII redaction tests
│   └── test_vector_store.py # Qdrant hybrid retrieval tests
├── Dockerfile               # Local container build definition (uv + Python 3.12-slim)
├── .dockerignore
├── .python-version
├── pyproject.toml
└── uv.lock
```

---

## 🚀 Getting Started

### 1. Clone & Configure Environment Variables
```bash
git clone https://github.com/omar-reda123/smart-cv-job-matcher.git
cd smart-cv-job-matcher
```

Create a `.env` file in the project root:
```env
QDRANT_URL=[https://your-cluster-url.qdrant.io](https://your-cluster-url.qdrant.io)
QDRANT_API_KEY=your_qdrant_api_key
GEMINI_API_KEY=your_gemini_api_key
```

---

### Option A: Local Development with `uv` (Recommended)

1. **Install dependencies from `uv.lock`:**
   ```bash
   uv sync --frozen
   ```

2. **(Optional) Run data ingestion & evaluation scripts:**
   ```bash
   uv run python scripts/fetch_hf_jobs.py
   uv run python scripts/ingest_jobs.py
   uv run python scripts/evaluate.py
   ```

3. **Launch the Streamlit interface:**
   ```bash
   uv run streamlit run app.py
   ```
   Open **`http://localhost:8501`** in your browser, upload a PDF CV, and click **Find Matching Jobs**.

---

### Option B: Build & Run Locally with Docker

1. **Build the Docker image locally:**
   ```bash
   docker build -t cv-job-matching:latest .
   ```

2. **Run the container with local embedding cache mounted:**
   ```bash
   docker run --rm -p 8501:8501 \
     --env-file .env \
     -e FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
     -e HF_HUB_OFFLINE=1 \
     -v "$(pwd)/.cache/fastembed:/app/.cache/fastembed" \
     cv-job-matching:latest
   ```
   *(If `.cache/fastembed` has not been populated yet, omit `-e HF_HUB_OFFLINE=1` on the first run so models download once into the mounted folder).*

---

## 🧪 Running Tests

Run the `pytest` suite to verify the parser, embedder, vector store, and analyzer modules:

```bash
uv run pytest
```