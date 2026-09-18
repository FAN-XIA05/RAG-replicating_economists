from chromadb import PersistentClient
from embedder import embed
from config import CHROMA_DIR, COLLECTION_NAME

client = PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME)

embedder = embed


def search(query: str, top_k: int = 20):
    """
    Search similar chunks from ChromaDB.
    """
    query_embedding = embedder(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    return results

MAX_PREVIEW_LENGTH = 800
if __name__ == "__main__":

    while True:

        query = input("\nQuestion (type 'exit' to quit): ")

        if query.lower() == "exit":
            break

        results = search(query)

        print("=" * 80)

        for i in range(len(results["documents"][0])):

            metadata = results["metadatas"][0][i]
            text = results["documents"][0][i]
            score = results["distances"][0][i]

            print(f"[{i+1}] Score : {score:.4f}")
            print(f"File     : {metadata['file_name']}")
            print(f"Header   : {metadata['header_path']}")
            print("-" * 80)
            print(text[:MAX_PREVIEW_LENGTH])
            print("=" * 80)

        preview = text

        if len(preview) > MAX_PREVIEW_LENGTH:
            preview = preview[:MAX_PREVIEW_LENGTH] + "..."

        print (preview)