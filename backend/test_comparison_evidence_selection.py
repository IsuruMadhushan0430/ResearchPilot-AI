
from app.agents.comparative_synthesis_agent import (
    build_comparison_prompt,
    COMPARISON_OUTPUT_SCHEMA,
    parse_json_response
)

from app.integrations.ollama_client import ollama_client


def main():

    papers = [
        {
            "paper_id": 2,
            "title": "Paper 2",
            "authors": "Research Group A",
            "publication_year": 2023,
            "abstract": ""
        },
        {
            "paper_id": 5,
            "title": "Paper 5",
            "authors": "Research Group B",
            "publication_year": 2024,
            "abstract": ""
        }
    ]

    evidence = [
        {
            "evidence_id": "P2_E001",
            "paper_id": 2,
            "paper_title": "Paper 2",
            "category": "research_gap",
            "claim": (
                "Limited number of studies explore "
                "deep learning integration."
            ),
            "evidence_quote": (
                "Few studies have explored the integration "
                "of deep learning into safety management."
            ),
            "evidence_origin": "current_study",
            "page_number": 2
        },
        {
            "evidence_id": "P2_E005",
            "paper_id": 2,
            "paper_title": "Paper 2",
            "category": "limitation",
            "claim": (
                "Insufficient training samples can cause "
                "overfitting."
            ),
            "evidence_quote": (
                "Insufficient training samples in industrial "
                "settings may reduce model accuracy and "
                "efficiency due to overfitting."
            ),
            "evidence_origin": "previous_study",
            "page_number": 5
        },
        {
            "evidence_id": "P5_E001",
            "paper_id": 5,
            "paper_title": "Paper 5",
            "category": "limitation",
            "claim": (
                "Lack of data and small training samples "
                "limit recognition of unsafe behaviors."
            ),
            "evidence_quote": (
                "The lack of data and limited training "
                "samples mean some unsafe behaviors "
                "cannot be recognized."
            ),
            "evidence_origin": "unclear",
            "page_number": 8
        }
    ]

    research_question = (
        "What are the limitations of deep learning "
        "in workplace safety monitoring?"
    )

    system_prompt = """
You are a rigorous academic research comparison assistant.

Compare independent research publications using
only their supplied evidence.

Select evidence by its actual meaning.
Every citation must independently support its claim.
Do not infer shared limitations from category similarity.
Respect evidence origins and follow the JSON schema.
Return empty arrays when evidence is insufficient.
"""

    user_prompt = build_comparison_prompt(
        research_question=research_question,
        papers=papers,
        evidence=evidence
    )

    print("\nGENERATING COMPARISON WITH OLLAMA")
    print("=" * 65)

    raw_response = ollama_client.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_format=COMPARISON_OUTPUT_SCHEMA
    )

    comparison = parse_json_response(raw_response)

    if not isinstance(comparison, dict):
        raise ValueError("Invalid comparison response.")

    print("\nGENERATED COMPARISON")
    print("=" * 65)

    import json

    print(json.dumps(
        comparison,
        indent=4,
        ensure_ascii=False
    ))

    print("\nEVIDENCE SELECTION CHECK")
    print("=" * 65)

    claims = comparison.get("common_limitations", [])

    expected_ids = {"P2_E005", "P5_E001"}

    if not claims:
        print("NO CLAIM GENERATED")
        print("The model found insufficient evidence.")
        return

    for index, claim in enumerate(claims):

        selected_ids = set(claim.get("evidence_ids", []))

        print(f"\nClaim {index + 1}:")
        print(claim.get("claim"))

        print("Selected evidence:", sorted(selected_ids))

        if expected_ids.issubset(selected_ids):

            print("PASS: Expected relevant evidence selected.")

        elif "P2_E001" in selected_ids:

            print(
                "WARNING: Irrelevant research-gap evidence "
                "was selected for a training-data limitation."
            )

        else:

            print(
                "REVIEW: The selected evidence differs "
                "from the expected evidence."
            )


if __name__ == "__main__":
    main()
