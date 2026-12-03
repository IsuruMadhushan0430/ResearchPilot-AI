import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

CHUNK_DIR = BASE_DIR / "storage" / "chunks"


def save_chunks(paper_id: int, chunks: list[dict]) -> str:

    CHUNK_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = CHUNK_DIR / f"{paper_id}.json"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    return str(output_path)