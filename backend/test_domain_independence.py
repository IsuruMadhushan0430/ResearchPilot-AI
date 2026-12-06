"""
Domain-independence smoke tests for ResearchPilot-AI's Analysis Agent.

Run from the backend directory:
    python .\test_domain_independence.py
"""

from app.agents.analysis_agent import (
    classify_evidence_sentence,
    normalize_analysis_categories,
)
from app.agents.planning_agent import validate_plan


def test_cross_domain_evidence_classification():
    examples = [
        (
            "The researchers conducted semi-structured interviews "
            "with 30 participants.",
            "methodology",
        ),
        (
            "The study applied logistic regression to estimate "
            "the relationship between the variables.",
            "technical_approach",
        ),
        (
            "The proposed model achieved an accuracy of 94%.",
            "reported_result",
        ),
        (
            "The small sample size limits the generalizability "
            "of the findings.",
            "limitation",
        ),
        (
            "Few studies have examined this relationship "
            "in longitudinal settings.",
            "research_gap",
        ),
    ]

    for sentence, expected_category in examples:
        actual = classify_evidence_sentence(sentence)
        assert actual == expected_category, (
            f"Expected {expected_category!r}, got {actual!r}: "
            f"{sentence}"
        )


def test_main_findings_are_not_domain_keyword_dependent():
    facts = [
        {"fact_id": "FACT_001", "category": "methodology"},
        {"fact_id": "FACT_002", "category": "technical_approach"},
        {"fact_id": "FACT_003", "category": "reported_result"},
        {"fact_id": "FACT_004", "category": "limitation"},
        {"fact_id": "FACT_005", "category": "research_gap"},
    ]

    analysis = normalize_analysis_categories({}, facts)

    assert analysis["main_findings"] == [
        "FACT_001",
        "FACT_002",
        "FACT_003",
    ]
    assert analysis["methodologies"] == ["FACT_001"]
    assert analysis["technical_approaches"] == ["FACT_002"]
    assert analysis["reported_results"] == ["FACT_003"]
    assert analysis["limitations"] == ["FACT_004"]
    assert analysis["research_gaps"] == ["FACT_005"]


def test_planning_accepts_different_research_domains():
    base_plan = {
        "research_objective": "Examine the research problem.",
        "subtopics": ["Methods", "Evidence"],
        "search_queries": ["academic research query"],
        "inclusion_criteria": ["Peer-reviewed studies"],
        "exclusion_criteria": ["Duplicate records"],
        "expected_outputs": ["Evidence synthesis"],
    }

    for domain in ["Computer Science", "Sociology", "Medicine", "Interdisciplinary"]:
        plan = dict(base_plan, research_domain=domain)
        validated = validate_plan(plan)
        assert validated["research_domain"] == domain




if __name__ == "__main__":
    test_cross_domain_evidence_classification()
    test_main_findings_are_not_domain_keyword_dependent()
    test_planning_accepts_different_research_domains()
    print("PASS: cross-domain evidence classification")
    print("PASS: domain-independent main finding selection")
    print("PASS: planning accepts multiple research domains")
    print("DOMAIN-INDEPENDENCE TESTS PASSED")

