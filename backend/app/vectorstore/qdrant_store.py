from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.core.config import QDRANT_URL, QDRANT_COLLECTION

client = QdrantClient(url=QDRANT_URL)


def initialize_qdrant():
    if not client.collection_exists(QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE
            )
        )

    return client.get_collection(QDRANT_COLLECTION)


def test_qdrant_connection():
    return client.get_collections()