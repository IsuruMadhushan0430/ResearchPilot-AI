import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
CHUNK_DIR = BASE_DIR / "storage" / "chunks"


def save_chunks(paper_id: int, chunks: list[dict]) -> str:
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)

    output_path = CHUNK_DIR / f"{paper_id}.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    return str(output_path)


def load_chunks(paper_id: int) -> list[dict] | None:
    input_path = CHUNK_DIR / f"{paper_id}.json"

    if not input_path.exists():
        return None

    with open(input_path, "r", encoding="utf-8") as file:
        return json.load(file)
