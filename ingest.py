from pathlib import Path

import chromadb
from tqdm import tqdm

from chunker import process_all_markdown
from config import BATCH_SIZE, CHROMA_DIR, COLLECTION_NAME, INPUT_DIR
from embedder import embed


def build_ids(metadatas: list[dict]) -> list[str]:
    return [f"{metadata['source_path']}::chunk-{metadata['chunk_id']}" for metadata in metadatas]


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

    for start in tqdm(range(0, len(documents), BATCH_SIZE), desc="Ingesting"):
        batch_docs = documents[start : start + BATCH_SIZE]
        texts = [doc.page_content for doc in batch_docs]
        metadatas = [doc.metadata for doc in batch_docs]
        ids = build_ids(metadatas)
        embeddings = embed(texts)

        collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings.tolist(),
        )

    print(f"Ingested {len(documents)} chunks into collection: {collection_name}")
    return len(documents)


if __name__ == "__main__":
    ingest_markdown_to_chroma()
