import json
from pathlib import Path

from app.document_processing.embedding_generator import (
    embedding_generator
)

CHUNKS_FILE = Path("storage/chunks/1.json")


def main():

    if not CHUNKS_FILE.exists():
        print("Chunks file not found:", CHUNKS_FILE)
        return

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks available.")
        return

    print("Total chunks:", len(chunks))

    # Test with the first 3 chunks to limit CPU usage.
    selected_chunks = chunks[:3]

    texts = [
        chunk["text"]
        for chunk in selected_chunks
    ]

    embeddings = embedding_generator.generate_embeddings(
        texts,
        batch_size=8
    )

    print("\nEmbedding generation successful!")

    for index, embedding in enumerate(embeddings):

        print(f"\nChunk {index + 1}")
        print("Vector dimensions:", len(embedding))
        print("First 5 values:", embedding[:5])

    query = "How can deep learning improve workplace safety?"

    query_embedding = (
        embedding_generator.generate_query_embedding(query)
    )

    print("\nQuery embedding dimensions:", len(query_embedding))


if __name__ == "__main__":
    main()