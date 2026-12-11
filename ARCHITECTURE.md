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
```
