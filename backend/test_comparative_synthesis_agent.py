
import time
from pprint import pprint

from app.agents.comparative_synthesis_agent import (
    compare_research_papers
)

print("=" * 70)
print("RESEARCHPILOT AI - COMPARATIVE SYNTHESIS AGENT TEST")
print("=" * 70)

research_question = (
    "What deep learning techniques are used for "
    "workplace safety monitoring, and what are their "
    "limitations?"
)

project_id = 1

# Use three publications already indexed in Qdrant.
selected_papers = [2, 4, 5]

print("\nResearch question:")
print(research_question)

print("\nSelected paper IDs:")
print(selected_papers)

start_time = time.perf_counter()

try:

    result = compare_research_papers(
        research_question=research_question,
        project_id=project_id,
        paper_ids=selected_papers,
        max_papers=3,
        max_chunks_per_paper=5
    )

    print("\n" + "=" * 70)
    print("COMPARATIVE SYNTHESIS TEST RESULT")
    print("=" * 70)

    print("\nStatus:", result.get("status"))
    print("Papers compared:", result.get("papers_compared"))
    print(
        "Evidence records:",
        result.get("total_evidence_records", 0)
    )
    print(
        "Comparative claims:",
        result.get("total_comparative_claims", 0)
    )

    print("\nPAPER ANALYSES:")
    pprint(result.get("paper_analyses", []))

    print("\nCOMPARISON:")
    pprint(result.get("comparison"))

    print("\nANALYSIS ERRORS:")
    pprint(result.get("analysis_errors", []))

    print("\nVALIDATION ERRORS:")
    pprint(result.get("validation_errors", []))

    print(
        "\nTotal test execution time:",
        f"{time.perf_counter() - start_time:.2f} seconds"
    )

except Exception as error:

    print("\nAGENT 5 TEST FAILED")
    print(type(error).__name__, str(error))

    raise

print("\n" + "=" * 70)
