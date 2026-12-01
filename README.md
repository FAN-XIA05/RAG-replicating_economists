<img width="2392" height="1492" alt="Image 01-12-2026 at 21 24" src="https://github.com/user-attachments/assets/2c5b91d4-e0f1-46f3-b561-329c3bc88fd2" />
# Markdown RAG Pipeline with BGE-M3 and ChromaDB
A lightweight Retrieval-Augmented Generation (RAG) pipeline for Markdown documents. The project supports Markdown header-aware chunking, token-based chunking, BGE-M3 embeddings, and ChromaDB vector storage.
## Features

- Markdown Header-aware chunking
- Token-based chunking (700 / 120 overlap)
- Paragraph-aware splitting
- Code block preservation
- Table preservation
- Metadata generation
- BGE-M3 embeddings
- ChromaDB vector database
- Semantic search

## Project Structure
- md_rag/

- config.py

- chunker.py

- embedder.py

- ingest.py

- querywReranker.py

- input_md/

- chroma_db/

- skill.md

- darwin_evolve.py

## Pipeline⭐️
Markdown Files
        │
        ▼
Header Splitter
        │
        ▼
Paragraph-aware Chunking
        │
        ▼
Token-based Chunking
        │
        ▼
Metadata Generation
        │
        ▼
BGE-M3 Embedding
        │
        ▼
ChromaDB
        │
        ▼
Semantic Search

skill.md to guide LLM generate answers, and skill.md constantly evolve through darwin_evolve.py

## Installation
git clone ...

cd md_rag

pip install -r requirements.txt

## Build Database
python ingest.py

## Search 
python query_wReranker.py

## Configuration

### Path

- BASE_DIR 

- INPUT_DIR 

- CHROMA_DIR 

- COLLECTION_NAME 

### Embedding

- MODEL_NAME = "BAAI/bge-m3"

### Chunk 

CHUNK_SIZE = 700          # tokens

CHUNK_OVERLAP = 120 

### Reranking

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

### Skill.md

### Future Work

- Time-Award Vector Search
  
- Multi-query Retrieval

- Incremental Update

### Requirement.txt
- chromadb
- sentence-transformers
- transformers
- langchain-text-splitters
- torch
- tqdm

### ChromaDB Collection Visualizaton:
<img width="2392" height="1492" alt="Image Chroma DB collection visualization at 21 24" src="https://github.com/user-attachments/assets/9f676fc6-aa50-426a-8cf9-82bd0a226bef" />
