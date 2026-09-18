import time
from pathlib import Path
from tqdm import tqdm
import chromadb
import numpy as np

from chunker import process_all_markdown
from config import BATCH_SIZE, CHROMA_DIR, COLLECTION_NAME, INPUT_DIR
from embedder import embed

def build_ids(metadatas: list[dict]) -> list[str]:
    return [f"{metadata['source_path']}::chunk-{metadata['chunk_id']}" for metadata in metadatas]


def embed_with_retry(texts: list[str], max_retries: int = 3) -> np.ndarray:
    """带重试的 embedding，VPN 不稳定时自动重试"""
    for attempt in range(max_retries):
        try:
            return embed(texts)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt  # 指数退避: 1s, 2s, 4s
            print(f"  ⚠️  Embedding failed ({e}), retrying in {wait}s... ({attempt+1}/{max_retries})")
            time.sleep(wait)


def ingest_markdown_to_chroma(
    input_dir: str | Path = INPUT_DIR,
    chroma_dir: str | Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    input_dir = Path(input_dir)
    chroma_dir = Path(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    documents = process_all_markdown(input_dir)
    if not documents:
        print(f"No markdown files found in: {input_dir}")
        return 0

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # 断点续传：先查库里已有的 ID
    existing_ids = set()
    try:
        existing_ids = set(collection.get()["ids"])
        print(f"Found {len(existing_ids)} existing records, skipping...")
    except Exception:
        pass

    # 过滤已存在的
    new_docs = [d for d in documents if build_ids([d.metadata])[0] not in existing_ids]
    print(f"New chunks to ingest: {len(new_docs)}")

    if not new_docs:
        print("Nothing new to ingest.")
        return len(existing_ids)

    # 减小 batch size 降低失败概率（如果 BATCH_SIZE=100，改成 20）
    SAFE_BATCH_SIZE = min(BATCH_SIZE, 20)

    for start in tqdm(range(0, len(new_docs), SAFE_BATCH_SIZE), desc="Ingesting"):
        batch_docs = new_docs[start : start + SAFE_BATCH_SIZE]
        texts = [doc.page_content for doc in batch_docs]
        metadatas = [doc.metadata for doc in batch_docs]
        ids = build_ids(metadatas)

        try:
            embeddings = embed_with_retry(texts)
            collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings.tolist(),
            )
        except Exception as e:
            print(f"\n❌ Failed at batch {start}-{start+SAFE_BATCH_SIZE}: {e}")
            print("You can re-run the script later, it will resume from here.")
            raise

    print(f"Ingested {len(new_docs)} new chunks into collection: {collection_name}")
    return collection.count()


if __name__ == "__main__":
    ingest_markdown_to_chroma()




import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_collection("markdown_docs")
print(f"库里已有: {col.count()} 条")

# 看最后一条的 chunk_id 是多少
results = col.get(limit=1, offset=col.count()-1, include=["metadatas"])
if results["metadatas"]:
    print(f"最后入库的 chunk_id: {results['metadatas'][0]['chunk_id']}")