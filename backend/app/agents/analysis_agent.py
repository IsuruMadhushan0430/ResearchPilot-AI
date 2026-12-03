
import json

from app.vectorstore.semantic_search import (
    search_relevant_chunks
)

from app.integrations.ollama_client import (
    ollama_client
)


def analyze_research(
    research_question: str,
    project_id: int,
    max_chunks: int = 10
) -> dict:

    if not research_question or not research_question.strip():
        raise ValueError("Research question cannot be empty.")

    if not 1 <= max_chunks <= 30:
        raise ValueError("max_chunks must be between 1 and 30.")

    print("\nStarting Research Analysis Agent...")

    # Step 1: Retrieve relevant research chunks.
    search_result = search_relevant_chunks(
        query=research_question,
        project_id=project_id,
        limit=max_chunks,
        score_threshold=0.30
    )

    chunks = search_result["results"]

    if not chunks:
        return {
            "agent": "Analysis Agent",
            "status": "no_evidence",
            "message": "No relevant research chunks found.",
            "analysis": None,
            "sources": []
        }

    # Step 2: Prepare research evidence.
    evidence = []

    for index, chunk in enumerate(chunks, start=1):

        evidence.append({
            "source_number": index,
            "paper_id": chunk["paper_id"],
            "paper_title": chunk["paper_title"],
            "page_number": chunk["page_number"],
            "similarity_score": chunk["similarity_score"],
            "text": chunk["text"]
        })

    evidence_text = ""

    for item in evidence:

        evidence_text += f"""
SOURCE {item['source_number']}

Paper: {item['paper_title']}
Paper ID: {item['paper_id']}
Page: {item['page_number']}
Similarity: {item['similarity_score']}

Research Content:
{item['text']}

--------------------------------------------------
"""

    # Step 3: Construct the analysis prompt.
    system_prompt = """
You are an expert academic research analysis agent.

Your responsibility is to analyze academic research evidence.

Rules:
- Use only the supplied research evidence.
- Never invent research findings or statistics.
- Distinguish explicit findings from inferred research gaps.
- Reference evidence using SOURCE numbers.
- If information is unavailable, clearly state that.
- Return only valid JSON without Markdown code fences.
"""

    user_prompt = f"""
RESEARCH QUESTION:
{research_question}

RESEARCH EVIDENCE:
{evidence_text}

Analyze the evidence and return JSON using this structure:

{{
    "main_findings": [],
    "methodologies": [],
    "technical_approaches": [],
    "reported_results": [],
    "limitations": [],
    "research_gaps": [],
    "relevance_to_question": "",
    "overall_summary": "",
    "evidence_quality_notes": []
}}
"""

    # Step 4: Ask the local LLM to analyze the evidence.
    print("Analyzing research evidence with Ollama...")

    response = ollama_client.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt
    )

    # Step 5: Parse the JSON response.
    try:

        cleaned_response = response.strip()

        if cleaned_response.startswith("```"):
            cleaned_response = cleaned_response.split(
                "\n", 1
            )[1]

            cleaned_response = cleaned_response.rsplit(
                "```", 1
            )[0]

        analysis = json.loads(cleaned_response)

    except (json.JSONDecodeError, AttributeError, TypeError):

        return {
            "agent": "Analysis Agent",
            "status": "invalid_response",
            "message": "Ollama returned an invalid JSON response.",
            "raw_response": str(response),
            "sources": evidence
        }

    # Step 6: Return structured analysis.
    return {
        "agent": "Analysis Agent",
        "status": "completed",
        "research_question": research_question,
        "total_chunks_analyzed": len(chunks),
        "analysis": analysis,
        "sources": evidence
    }
