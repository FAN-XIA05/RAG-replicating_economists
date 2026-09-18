from pathlib import Path

# ========= Path =========

BASE_DIR = Path(__file__).parent

INPUT_DIR = BASE_DIR / "input_md"

CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "markdown_docs"

# ========= Embedding =========

MODEL_NAME = "BAAI/bge-m3"

# ========= Reranking =========

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

# ========= Chunk =========

CHUNK_SIZE = 700          # tokens

CHUNK_OVERLAP = 120       # tokens

HEADERS = [
    ("#", "H1"),
    ("##", "H2"),
    ("###", "H3"),
    ("####", "H4"),
]

# Minimum chunk

# 小于这个 token 数则和上一块合并
MIN_CHUNK_SIZE = 150

# Retrieval

TOP_K_RETRIEVE = 20

TOP_K_FINAL = 5

# Embedding Batch Size

BATCH_SIZE = 32

# LLM
LLM_PROVIDER = "DeepSeek"   

LLM_MODEL = " "

LLM_API_KEY = " "

LLM_BASE_URL = "https://api.deepseek.com"

