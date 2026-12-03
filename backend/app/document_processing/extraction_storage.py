import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

EXTRACTION_DIR = BASE_DIR / "storage" / "extracted"


def save_extraction(paper_id: int, extraction: dict) -> str:

    EXTRACTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = EXTRACTION_DIR / f"{paper_id}.json"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            extraction,
            file,
            ensure_ascii=False,
            indent=4
        )

    return str(output_path)