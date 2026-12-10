# German Legal RAG Assistant

An end-to-end, multilingual Retrieval-Augmented Generation (RAG) system for querying German Federal Law (*Bundesrecht*). Built with **Qdrant** hybrid search (Dense + Sparse BM25 via Reciprocal Rank Fusion), **Cross-Encoder reranking**, **LLM query normalization and translation into *Amtsdeutsch* + Multi-Query generation**, and a streaming **Streamlit** chat interface.

> **Disclaimer:** This project is an informational retrieval and AI engineering demonstration. It does **not** constitute legal advice (*keine Rechtsberatung*).

## Key Features

- **Multilingual Query Rewriting (*Amtsdeutsch*):** Accepts questions in any language, resolves conversational follow-ups, translates intent into formal German legal terminology, and generates 3 diverse search queries without hallucinating statutory section numbers (`§` / `Art.`).
- **Session History Context:** Allows users to continue their conversation with previous queries and results retrieved during the current session.
- **True Hybrid Retrieval in Qdrant:** Combines dense semantic embeddings (`litillabs/litil-embed-0.6b`, 1024d) with server-side sparse lexical search (`Qdrant/bm25` with IDF weighting) fused via **Reciprocal Rank Fusion (RRF)**.
- **Two-Stage Cross-Encoder Reranking & Context Expansion:** Reranks top RRF candidates using `BAAI/bge-reranker-base` with a relevance score threshold and expands adjacent statutory sections (`order ± 1`) to capture neighboring legal provisions before LLM synthesis.
- **CPU Memory Optimization (`torchao` INT8 Quantization):** Automatically detects `cuda`, `mps`, or `cpu` execution, using `bfloat16` on GPU/MPS and applying `torchao` INT8 dynamic activation/weight quantization on CPU deployments (such as Streamlit Community Cloud) to reduce RAM usage.
- **Structure-Aware Legal Chunking:** Splits statutes along legal boundaries (`§`, `Artikel`, `Art.`, numbered clauses) using token-aware chunking (`512` tokens, `64` overlap) and prepends hierarchical statutory headers (`book_code`, `kurzue`, `section`, `title`) to every chunk.
- **High-Throughput Resumable Ingestion:** Uses a producer-consumer pipeline (`queue.Queue` + background upload workers), deterministic `uuid5` point IDs, and `doknr` deduplication to index the Hugging Face `openlegaldata/laws-germany` dataset.
- **Grounded Streaming Responses & Citations:** Streams responses in the user's original language while preserving exact German legal citations (e.g., `§ 355 Abs. 2 BGB`) and exposing retrieved excerpts and rerank scores in the UI.

## Tech Stack

- **Vector Database:** [Qdrant](https://qdrant.tech/) (Cloud or local Docker)
- **UI:** Streamlit
- **Dense Embeddings:** `litillabs/litil-embed-0.6b` (`sentence-transformers` + `torchao` INT8 quantization on CPU)
- **Sparse Embeddings:** `Qdrant/bm25` via `fastembed`
- **Reranker:** `BAAI/bge-reranker-base` (`fastembed`)
- **Chunking:** `RecursiveCharacterTextSplitter` (`langchain_text_splitters`)
- **Query Rewriting & Validation:** `pydantic`
- **LLM Inference:** Groq API (`openai/gpt-oss-20b` for structured query rewriting, `openai/gpt-oss-120b` for grounded synthesis)
- **Dataset:** [`openlegaldata/laws-germany`](https://huggingface.co/datasets/openlegaldata/laws-germany)

## Architecture

```text
User Question (Any Language) + Chat History
       │
       ▼
┌──────────────────────────────────────────┐
│  LLM Query Rewriter (Groq)               │
│  • Detects language & legal intent       │
│  • Resolves follow-up context            │
│  • Generates 3 formal German queries     │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  Qdrant Hybrid Search (Prefetch + RRF)   │
│  • Dense: litillabs/litil-embed-0.6b     │
│  • Sparse: Qdrant/bm25 (IDF)             │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  Cross-Encoder Reranker & Expansion      │
│  • BAAI/bge-reranker-base                │
│  • Filters by relevance score threshold  │
│  • Expands adjacent sections (order ± 1) │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  Grounded LLM Synthesis (Streaming)      │
│  • Answers strictly from <context>       │
│  • Preserves German statutory citations  │
└──────────────────────────────────────────┘
```

## Project Structure

```text
.
├── app.py           # Streamlit chat UI with real-time streaming & source inspector
├── query.py         # Query rewriting, Qdrant RRF hybrid search, reranking & LLM streaming
├── data.py          # Multi-threaded dataset ingestion pipeline from Hugging Face to Qdrant
├── chunking.py      # Token-aware legal text splitter with contextual statutory headers
├── collection.py    # Qdrant collection initialization (dense + sparse IDF configuration)
├── config.py        # Cached embedding & reranker loaders (CUDA/MPS bfloat16 + CPU INT8 quantization)
└── README.md        # Project documentation
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/illyadmytrenko/qdrant_german_legal_rag.git
cd qdrant_german_legal_rag
```

### 2. Install Dependencies

```bash
pip install streamlit qdrant-client sentence-transformers fastembed transformers langchain-text-splitters datasets groq pydantic python-dotenv huggingface-hub torch torchao
```

### 3. Configure Environment Variables

Create a `.env` file in the root directory:

```env
API_ENDPOINT=https://your-qdrant-cluster-url.qdrant.io
API_KEY=your_qdrant_api_key
HF_TOKEN=your_huggingface_token
GROQ_API_KEY=your_groq_api_key
```

### 4. Create the Qdrant Collection & Ingest Data

Initialize the Qdrant collection and run the ingestion pipeline to index German federal statutes:

```bash
python collection.py
python data.py
```

### 5. Launch the Streamlit App

```bash
streamlit run app.py
```

## Usage in the Web UI

1. **Ask a Question:** Type your legal question in any language (e.g., English, German, or Russian). Follow-up questions are automatically resolved using conversation history.
2. **Stream the Answer:** Watch the assistant generate a structured, grounded response in your language with exact German statutory citations (e.g., `§ 573 BGB`).
3. **Inspect the Sources:** Expand **📚 Sources & Search Details** below the answer to review the translated German search queries, retrieved legal excerpts, and cross-encoder relevance scores.

## Example Queries

- **English:** *"Can a landlord terminate a residential lease early because a family member wants to move in?"*
- **German:** *"Welche Fristen gelten für den Widerruf eines Online-Kaufs?"*
- **Russian:** *"Какой штраф предусмотрен за оставление места ДТП в Германии?"*