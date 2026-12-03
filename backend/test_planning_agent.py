from pprint import pprint

from app.agents.planning_agent import create_research_plan


def main():

    research_question = (
        "How can deep learning and computer vision "
        "improve real-time workplace safety monitoring?"
    )

    print("=" * 65)
    print("RESEARCHPILOT AI - PLANNING AGENT")
    print("=" * 65)

    print("\nResearch question:")
    print(research_question)

    print("\nGenerating research plan...")

    result = create_research_plan(research_question)

    print("\nAgent:", result["agent"])
    print("Status:", result["status"])

    print("\nGENERATED RESEARCH PLAN")
    print("-" * 65)

    pprint(result["plan"], width=100)

    print("\nPLANNING AGENT TEST COMPLETED!")


if __name__ == "__main__":
    main()