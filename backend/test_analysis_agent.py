
from pprint import pprint

from app.agents.analysis_agent import analyze_research


print("=" * 65)
print("RESEARCHPILOT AI - ANALYSIS AGENT TEST")
print("=" * 65)

research_question = (
    "What deep learning techniques are used for "
    "workplace safety monitoring, and what are their limitations?"
)

project_id = 1

print("\nResearch question:")
print(research_question)

print("\nStarting Analysis Agent...")

try:

    result = analyze_research(
        research_question=research_question,
        project_id=project_id,
        max_chunks=5,
        paper_ids=[2]
    )

    print("\nANALYSIS AGENT RESULT")
    print("-" * 65)

    pprint(result, sort_dicts=False)

    print("\nAnalysis status:", result["status"])

except Exception as error:

    print("\nANALYSIS AGENT ERROR")
    print(str(error))

print("\nANALYSIS AGENT TEST COMPLETED!")
