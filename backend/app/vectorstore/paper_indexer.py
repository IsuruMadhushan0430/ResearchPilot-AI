import json
import uuid
from pathlib import Path

from qdrant_client.models import PointStruct

from app.vectorstore.qdrant_store import client
from app.core.config import QDRANT_COLLECTION
from app.document_processing.embedding_generator import (
    embedding_generator
)


def index_paper_chunks(
    paper_id: int,
    project_id: int,
    chunks_file: str,
    paper_title: str = "Unknown",
    doi: str = None
):

    file_path = Path(chunks_file)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        return {
            "status": "empty",
            "indexed_count": 0
        }

    indexed_count = 0
    batch_size = 8

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        embeddings = embedding_generator.generate_embeddings(
            texts,
            batch_size=batch_size
        )

        points = []

        for chunk, vector in zip(batch, embeddings):

            # Deterministic UUID prevents duplicate points
            # when the same paper chunk is indexed again.
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"researchpilot:{project_id}:{paper_id}:{chunk['chunk_id']}"
                )
            )

            payload = {
                "project_id": project_id,
                "paper_id": paper_id,
                "paper_title": paper_title,
                "doi": doi,
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "word_count": chunk["word_count"],
                "source_filename": chunk.get("source_filename"),
                "chunk_text": chunk["text"]
            }

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            )

        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=points,
            wait=True
        )

        indexed_count += len(points)

        print(
            f"Indexed {indexed_count}/{len(chunks)} chunks"
        )

    return {
        "status": "success",
        "paper_id": paper_id,
        "project_id": project_id,
        "indexed_count": indexed_count
    }