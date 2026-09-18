# visualize_chroma.py
import chromadb
import numpy as np
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

CHROMA_DIR = "./chroma_db"          # 改成你的路径
COLLECTION_NAME = "markdown_docs"   # 改成你的 collection 名


def visualize_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    # 拉取所有数据（如果数据量很大，建议加 limit）
    results = collection.get(include=["embeddings", "metadatas", "documents"])

    embeddings = np.array(results["embeddings"])
    metadatas = results["metadatas"]
    documents = results["documents"]

    print(f"Total chunks: {len(embeddings)}")
    print(f"Embedding dim: {embeddings.shape[1]}")

    # --- 1. t-SNE 降维到 2D ---
    print("Running t-SNE (this may take a while)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings)-1))
    coords_2d = tsne.fit_transform(embeddings)

    # --- 2. 准备 DataFrame ---
    import pandas as pd

    df = pd.DataFrame({
        "x": coords_2d[:, 0],
        "y": coords_2d[:, 1],
        "file": [m.get("file_name", "unknown") for m in metadatas],
        "header": [m.get("header_path", "") for m in metadatas],
        "source": [m.get("source_path", "") for m in metadatas],
        "tokens": [m.get("token_count", 0) for m in metadatas],
        "chunk_id": [m.get("chunk_id", 0) for m in metadatas],
        "structure": [m.get("structure_type", "") for m in metadatas],
        "text": [d[:200] + "..." if len(d) > 200 else d for d in documents],
    })

    # --- 3. Plotly 交互式散点图 ---
    fig = px.scatter(
        df,
        x="x",
        y="y",
        color="file",           # 按文件名着色
        size="tokens",          # 按 token 数决定点的大小
        hover_data=["header", "chunk_id", "structure", "text"],
        title=f"Chroma DB Collection: {COLLECTION_NAME} ({len(df)} chunks)",
        opacity=0.7,
    )

    fig.update_traces(marker=dict(line=dict(width=1, color="DarkSlateGrey")))
    fig.update_layout(
        width=1200,
        height=800,
        template="plotly_white",
    )

    # 保存为 HTML（用浏览器打开即可交互）
    output_file = "chroma_visualization.html"
    fig.write_html(output_file)
    print(f"Visualization saved to: {output_file}")
    fig.show()


if __name__ == "__main__":
    visualize_collection()