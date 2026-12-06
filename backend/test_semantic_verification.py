
import json
from unittest.mock import patch

from app.agents.comparative_synthesis_agent import (
    verify_comparison_evidence,
    build_comparison_prompt
)


def build_evidence():

    return {
        "P2_E001": {
            "paper_id": 2,
            "paper_title": "Paper 2",
            "category": "LIMITATION",
            "claim": "Sensor failure affects detection over long distances.",
            "evidence_quote": (
                "Sensor failure over long distances can "
                "reduce the reliability of detection."
            ),
            "evidence_origin": "current_study",
            "page_number": 5
        },

        "P4_E001": {
            "paper_id": 4,
            "paper_title": "Paper 4",
            "category": "LIMITATION",
            "claim": "Data privacy and security are concerns.",
            "evidence_quote": (
                "Privacy and security concerns arise "
                "when collecting workplace monitoring data."
            ),
            "evidence_origin": "current_study",
            "page_number": 7
        },

        "P5_E001": {
            "paper_id": 5,
            "paper_title": "Paper 5",
            "category": "LIMITATION",
            "claim": "Sensor failure affects detection reliability.",
            "evidence_quote": (
                "Sensor failures can reduce detection reliability "
                "in environments with long monitoring distances."
            ),
            "evidence_origin": "current_study",
            "page_number": 8
        }
    }


def build_comparison(evidence_ids):

    return {
        "similarities": [],
        "differences": [],
        "results_comparison": [],
        "contradictions": [],

        "common_limitations": [
            {
                "claim": (
                    "Both studies identify sensor failure "
                    "as a limitation."
                ),
                "evidence_ids": evidence_ids
            }
        ],

        "cross_study_research_gaps": [],
        "overall_conclusion": [],
        "evidence_quality_notes": []
    }


def run_verification(comparison, evidence, decisions):

    mocked_response = json.dumps({
        "decisions": decisions
    })

    with patch(
        "app.agents.comparative_synthesis_agent."
        "ollama_client.generate",
        return_value=mocked_response
    ):

        return verify_comparison_evidence(
            comparison,
            evidence
        )


# --------------------------------------------------
# TEST 1: FALSE SHARED LIMITATION
# --------------------------------------------------

def test_false_shared_limitation():

    evidence = build_evidence()

    comparison = build_comparison([
        "P2_E001",
        "P4_E001"
    ])

    decisions = [
        {
            "field": "common_limitations",
            "claim_index": 0,
            "evidence_id": "P2_E001",
            "verdict": "supports",
            "reason": "The evidence describes sensor failure."
        },
        {
            "field": "common_limitations",
            "claim_index": 0,
            "evidence_id": "P4_E001",
            "verdict": "does_not_support",
            "reason": "The evidence describes privacy concerns."
        }
    ]

    result = run_verification(
        comparison,
        evidence,
        decisions
    )

    assert result["success"]

    assert len(
        result["comparison"]["common_limitations"]
    ) == 0

    print(
        "PASS: Different limitations cannot become "
        "a false shared limitation."
    )


# --------------------------------------------------
# TEST 2: VALID SHARED LIMITATION
# --------------------------------------------------

def test_valid_shared_limitation():

    evidence = build_evidence()

    comparison = build_comparison([
        "P2_E001",
        "P5_E001"
    ])

    decisions = [
        {
            "field": "common_limitations",
            "claim_index": 0,
            "evidence_id": "P2_E001",
            "verdict": "supports",
            "reason": "The evidence describes sensor failure."
        },
        {
            "field": "common_limitations",
            "claim_index": 0,
            "evidence_id": "P5_E001",
            "verdict": "supports",
            "reason": "The evidence independently describes sensor failure."
        }
    ]

    result = run_verification(
        comparison,
        evidence,
        decisions
    )

    accepted = result["comparison"]["common_limitations"]

    assert len(accepted) == 1

    assert set(
        accepted[0]["evidence_ids"]
    ) == {"P2_E001", "P5_E001"}

    print(
        "PASS: Two independent papers supporting "
        "the same limitation are accepted."
    )


# --------------------------------------------------
# TEST 3: UNCERTAIN VERDICT
# --------------------------------------------------

def test_uncertain_verdict():

    evidence = build_evidence()

    comparison = build_comparison([
        "P2_E001",
        "P5_E001"
    ])

    decisions = [
        {
            "field": "common_limitations",
            "claim_index": 0,
            "evidence_id": "P2_E001",
            "verdict": "supports",
            "reason": "Direct support."
        },
        {
            "field": "common_limitations",
            "claim_index": 0,
            "evidence_id": "P5_E001",
            "verdict": "uncertain",
            "reason": "The evidence is ambiguous."
        }
    ]

    result = run_verification(
        comparison,
        evidence,
        decisions
    )

    assert len(
        result["comparison"]["common_limitations"]
    ) == 0

    print(
        "PASS: Uncertain evidence cannot support a claim."
    )


# --------------------------------------------------
# TEST 4: MISSING VERIFIER DECISION
# --------------------------------------------------

def test_missing_verifier_decision():

    evidence = build_evidence()

    comparison = build_comparison([
        "P2_E001",
        "P5_E001"
    ])

    decisions = [
        {
            "field": "common_limitations",
            "claim_index": 0,
            "evidence_id": "P2_E001",
            "verdict": "supports",
            "reason": "Direct support."
        }
    ]

    result = run_verification(
        comparison,
        evidence,
        decisions
    )

    assert len(
        result["comparison"]["common_limitations"]
    ) == 0

    print(
        "PASS: Missing verifier decisions are rejected."
    )

# --------------------------------------------------
# TEST 5: COMPARISON PROMPT EVIDENCE SELECTION
# --------------------------------------------------

def test_comparison_prompt_evidence_selection():

    papers = [
        {
            "paper_id": 2,
            "title": "Paper 2"
        },
        {
            "paper_id": 5,
            "title": "Paper 5"
        }
    ]

    evidence = [
        {
            "evidence_id": "P2_E001",
            "paper_id": 2,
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

    prompt = build_comparison_prompt(
        research_question=(
            "What are the limitations of deep learning "
            "in workplace safety monitoring?"
        ),
        papers=papers,
        evidence=evidence
    )

    # Every evidence record must be available.
    assert "P2_E001" in prompt
    assert "P2_E005" in prompt
    assert "P5_E001" in prompt

    # Original evidence quotations must be preserved.
    assert (
        "Few studies have explored the integration"
        in prompt
    )

    assert (
        "Insufficient training samples in industrial"
        in prompt
    )

    assert (
        "The lack of data and limited training"
        in prompt
    )

    # Evidence must be grouped by publication.
    assert "VERIFIED EVIDENCE GROUPED BY PUBLICATION" in prompt

    # The semantic selection instructions must exist.
    assert "SELECT EVIDENCE BY SEMANTIC RELEVANCE" in prompt

    assert (
        "Evidence selection must be based on meaning"
        in prompt
    )

    assert (
        "Never select an evidence ID merely because"
        in prompt
    )

    print(
        "PASS: Comparison prompt preserves evidence "
        "and enforces semantic evidence selection."
    )

# --------------------------------------------------
# RUN TESTS
# --------------------------------------------------

if __name__ == "__main__":

    print("\nSEMANTIC VERIFICATION TESTS")
    print("=" * 60)

    test_false_shared_limitation()

    test_valid_shared_limitation()

    test_uncertain_verdict()

    test_missing_verifier_decision()

    test_comparison_prompt_evidence_selection()

    print("\nALL SEMANTIC VERIFICATION TESTS PASSED.")
