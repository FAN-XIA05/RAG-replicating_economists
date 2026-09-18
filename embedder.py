from sentence_transformers import SentenceTransformer
import torch

from config import MODEL_NAME

# Device

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

print(f"Embedding Device: {DEVICE}")

# Load Model
model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE
)

# Embedding Function
def embed(texts):

    """
    texts: List[str]
    return:
        numpy.ndarray
    """

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings