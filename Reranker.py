from FlagEmbedding import FlagReranker

from config import RERANKER_NAME

reranker = FlagReranker(
    RERANKER_NAME,
    use_fp16=False,
)

def rerank(query: str, documents: list[str]):

    pairs = [
        [query, doc]
        for doc in documents
    ]

    scores = reranker.compute_score(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked