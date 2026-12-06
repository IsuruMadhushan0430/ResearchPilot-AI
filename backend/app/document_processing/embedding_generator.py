from sentence_transformers import SentenceTransformer
from typing import List

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384

class EmbeddingGenerator:

    def __init__(self):
        print(f"Loading embedding model: {MODEL_NAME}")

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        print("Embedding model loaded successfully!")

    def generate_embeddings(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[List[float]]:

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return embeddings.tolist()

    def generate_query_embedding(self, query: str) -> List[float]:

        query = (
            "Represent this sentence for searching relevant passages: "
            + query
        )

        embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        return embedding.tolist()


embedding_generator = EmbeddingGenerator()