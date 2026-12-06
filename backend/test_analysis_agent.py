
import time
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

# Start execution timer
start_time = time.perf_counter()

try:

    result = analyze_research(
        research_question=research_question,
        project_id=project_id,
        max_chunks=30,
        paper_ids=[4]
    )

    # Stop execution timer
    end_time = time.perf_counter()

    execution_time = end_time - start_time

    print("\nANALYSIS AGENT RESULT")
    print("-" * 65)

    pprint(result, sort_dicts=False)

    print("\nAnalysis status:", result["status"])

    print("\nEXECUTION PERFORMANCE")
    print("-" * 65)
    print(f"Total execution time: {execution_time:.2f} seconds")
    print(f"Total execution time: {execution_time / 60:.2f} minutes")

except Exception as error:

    end_time = time.perf_counter()

    execution_time = end_time - start_time

    print("\nANALYSIS AGENT ERROR")
    print(str(error))

    print(f"\nExecution time before error: {execution_time:.2f} seconds")

print("\nANALYSIS AGENT TEST COMPLETED!")
