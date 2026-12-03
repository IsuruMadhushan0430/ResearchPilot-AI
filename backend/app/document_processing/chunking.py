import re


def clean_text(text: str) -> str:

    text = text.replace("\x00", " ")

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


def chunk_page(
    text: str,
    page_number: int,
    chunk_size: int = 800,
    overlap: int = 100
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be between 0 and chunk_size"
        )

    text = clean_text(text)

    if not text:
        return []

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk_words = words[start:end]

        if not chunk_words:
            continue

        chunks.append({
            "page_number": page_number,
            "start_word": start,
            "end_word": end,
            "text": " ".join(chunk_words),
            "word_count": len(chunk_words)
        })

        if end == len(words):
            break

    return chunks


def chunk_document(
    extraction: dict,
    chunk_size: int = 800,
    overlap: int = 100
) -> list[dict]:

    all_chunks = []

    for page in extraction.get("pages", []):

        page_chunks = chunk_page(
            text=page.get("text", ""),
            page_number=page.get("page_number"),
            chunk_size=chunk_size,
            overlap=overlap
        )

        all_chunks.extend(page_chunks)

    for index, chunk in enumerate(
        all_chunks,
        start=1
    ):

        chunk["chunk_id"] = index

        chunk["source_filename"] = (
            extraction.get("filename")
        )

    return all_chunks