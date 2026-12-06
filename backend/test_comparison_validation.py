
from app.agents.comparative_synthesis_agent import validate_comparison

evidence_lookup = {
    "P2_E001": {
        "paper_id": 2,
        "paper_title": "Paper 2",
        "category": "REPORTED_RESULT",
        "evidence_origin": "current_study"
    },
    "P4_E001": {
        "paper_id": 4,
        "paper_title": "Paper 4",
        "category": "REPORTED_RESULT",
        "evidence_origin": "current_study"
    },
    "P5_E001": {
        "paper_id": 5,
        "paper_title": "Paper 5",
        "category": "LIMITATION",
        "evidence_origin": "current_study"
    },
    "P4_E002": {
        "paper_id": 4,
        "paper_title": "Paper 4",
        "category": "TECHNICAL_APPROACH",
        "evidence_origin": "current_study"
    },
    "P5_E002": {
        "paper_id": 5,
        "paper_title": "Paper 5",
        "category": "TECHNICAL_APPROACH",
        "evidence_origin": "current_study"
    },
    "P2_E002": {
        "paper_id": 2,
        "paper_title": "Paper 2",
        "category": "RESEARCH_GAP",
        "evidence_origin": "unclear"
    },
    "P4_E003": {
        "paper_id": 4,
        "paper_title": "Paper 4",
        "category": "RESEARCH_GAP",
        "evidence_origin": "unclear"
    },
    "P4_E004": {
        "paper_id": 4,
        "paper_title": "Paper 4",
        "category": "LIMITATION",
        "evidence_origin": "current_study"
    },
    "P5_E003": {
    "paper_id": 5,
    "paper_title": "Paper 5",
    "category": "TECHNICAL_APPROACH",
    "evidence_origin": "previous_study"
    },
    "P2_E003": {
        "paper_id": 2,
        "paper_title": "Paper 2",
        "category": "TECHNICAL_APPROACH",
        "evidence_origin": "current_study"
    }
}

comparison = {
    "similarities": [],
    "differences": [
        {
            "claim": "The studies use different techniques.",
            "evidence_ids": ["P4_E002", "P5_E002"]
        },
        {
            "claim": "The selected studies use different techniques, with additional background information.",
            "evidence_ids": [
                "P4_E002",
                "P2_E003",
                "P5_E003"
            ]
        },
        {
            "claim": "The studies use different techniques.",
            "evidence_ids": [
                "P4_E002",
                "P5_E003"
            ]
        }
    ],
    "results_comparison": [
        {
            "claim": "Paper 2 and Paper 4 report different results.",
            "evidence_ids": ["P2_E001", "P4_E001", "P5_E001"]
        }
    ],
    "contradictions": [],
    "common_limitations": [
        {
            "claim": "Both studies have limitations.",
            "evidence_ids": ["P5_E001", "P4_E004"]
        }
    ],
    "cross_study_research_gaps": [
        {
            "claim": "Both studies identify research gaps.",
            "evidence_ids": ["P2_E002", "P4_E003"]
        }
    ],
    "overall_conclusion": [],
    "evidence_quality_notes": []
}

validated, errors = validate_comparison(
    comparison,
    evidence_lookup
)

print("\nVALIDATION RESULTS")
print("=" * 60)

for field, claims in validated.items():
    print(f"{field}: {len(claims)} accepted claim(s)")

print("\nVALIDATION ERRORS")
print("=" * 60)

for error in errors:
    print("-", error)

# Expected:
# differences: 1 accepted
# results_comparison: 1 accepted (Paper 5 limitation excluded)
# common_limitations: 1 accepted
# cross_study_research_gaps: 1 accepted
# --------------------------------------------------
# TARGETED CURRENT-STUDY VALIDATION TESTS
# --------------------------------------------------

accepted_differences = validated["differences"]

assert len(accepted_differences) == 2, (
    "Expected exactly two accepted difference claims."
)

# Background evidence must not appear in accepted citations.
background_claim = next(
    claim
    for claim in accepted_differences
    if "additional background information" in claim["claim"]
)

assert "P5_E003" not in background_claim["evidence_ids"], (
    "Previous-study evidence incorrectly appeared in accepted citations."
)

# The claim supported by only one current-study paper
# must be rejected.
assert not any(
    claim["evidence_ids"] == ["P4_E002", "P5_E003"]
    for claim in accepted_differences
), "A claim with only one current-study paper was incorrectly accepted."

assert any(
    "only 1 independent paper(s) support it" in error
    for error in errors
), "Expected an independent-paper validation error."

print("\nTARGETED VALIDATION TESTS")
print("=" * 60)
print("PASS: Two current-study papers support a comparison.")
print("PASS: Previous-study evidence is excluded from citations.")
print("PASS: One current-study paper plus background evidence is rejected.")
print("ALL TARGETED VALIDATION TESTS PASSED.")
