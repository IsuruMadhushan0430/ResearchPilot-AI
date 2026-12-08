from sqlalchemy.orm import Session

from app.models import ResearchProject

from app.agents.planning_agent import create_research_plan
from app.agents.discovery_agent import discover_research_papers
from app.agents.retrieval_agent import retrieve_research_papers
from app.agents.analysis_agent import analyze_research
from app.agents.comparative_synthesis_agent import compare_research_papers
from app.agents.verification_agent import verify_comparative_synthesis

from app.research.paper_storage import (
    save_papers_to_project,
    get_project_papers_with_ids
)


def _normalise_title(title):
    return " ".join((title or "").strip().lower().split())


def _match_discovered_papers(discovered_papers, saved_papers):
    """
    Match discovered papers to their PostgreSQL records.
    DOI is preferred; title and publication year are the fallback.
    """

    matched = []
    used_ids = set()

    for discovered in discovered_papers:

        doi = (discovered.get("doi") or "").strip().lower()
        title = _normalise_title(discovered.get("title"))
        year = discovered.get("publication_year")

        match = None

        if doi:
            for saved in saved_papers:
                saved_doi = (saved.get("doi") or "").strip().lower()

                if saved_doi == doi:
                    match = saved
                    break

        if match is None and title:
            for saved in saved_papers:

                if saved.get("paper_id") in used_ids:
                    continue

                if _normalise_title(saved.get("title")) != title:
                    continue

                if saved.get("publication_year") == year:
                    match = saved
                    break

        if match is not None:
            paper_id = match.get("paper_id")

            if paper_id not in used_ids:
                matched.append(match)
                used_ids.add(paper_id)

    return matched


def run_research_workflow(
    research_question: str,
    project_id: int,
    db: Session,
    max_discovered_papers: int = 10,
    max_retrieval_papers: int = 5,
    analysis_max_chunks: int = 10,
    synthesis_max_papers: int = 5,
    synthesis_max_chunks_per_paper: int = 5,
    persist_verification: bool = True
) -> dict:
    """
    Execute the complete ResearchPilot-AI research workflow.

    Agents:
        1. Planning
        2. Discovery
        3. Retrieval
        4. Analysis
        5. Comparative Synthesis
        6. Citation and Evidence Verification

    Existing agent implementations are called without modifying them.
    Partial results are preserved when a later stage fails.
    """

    research_question = (research_question or "").strip()

    if len(research_question) < 10:
        raise ValueError(
            "Research question must contain at least 10 characters."
        )

    project = db.query(ResearchProject).filter(
        ResearchProject.id == project_id
    ).first()

    if not project:
        raise ValueError(
            f"Research project {project_id} was not found."
        )

    stages = {}

    # --------------------------------------------------
    # 1. PLANNING AGENT
    # --------------------------------------------------

    try:
        planning_result = create_research_plan(research_question)
        stages["planning"] = planning_result

    except Exception as exc:
        stages["planning"] = {
            "agent": "Planning Agent",
            "status": "failed",
            "error": str(exc)
        }

        return {
            "workflow_status": "failed",
            "project_id": project_id,
            "research_question": research_question,
            "stages": stages
        }

    if planning_result.get("status") != "completed":
        return {
            "workflow_status": "failed",
            "project_id": project_id,
            "research_question": research_question,
            "stages": stages
        }

    # --------------------------------------------------
    # 2. DISCOVERY AGENT
    # --------------------------------------------------

    try:
        discovery_result = discover_research_papers(
            planning_result=planning_result,
            max_total_papers=max_discovered_papers
        )

        stages["discovery"] = discovery_result

    except Exception as exc:
        stages["discovery"] = {
            "agent": "Discovery Agent",
            "status": "failed",
            "error": str(exc)
        }

        return {
            "workflow_status": "failed",
            "project_id": project_id,
            "research_question": research_question,
            "stages": stages
        }

    discovered_papers = discovery_result.get("papers", [])

    if not discovered_papers:
        return {
            "workflow_status": "failed",
            "project_id": project_id,
            "research_question": research_question,
            "message": "No research papers were discovered.",
            "stages": stages
        }

    # --------------------------------------------------
    # 3. SAVE PAPERS AND RETRIEVE DATABASE IDS
    # --------------------------------------------------

    try:
        storage_result = save_papers_to_project(
            db=db,
            project_id=project_id,
            discovered_papers=discovered_papers
        )

        saved_papers = get_project_papers_with_ids(
            db=db,
            project_id=project_id
        )

        selected_papers = _match_discovered_papers(
            discovered_papers,
            saved_papers
        )

        stages["paper_storage"] = {
            "status": "completed",
            "storage": storage_result,
            "matched_papers": len(selected_papers),
            "papers": selected_papers
        }

    except Exception as exc:
        stages["paper_storage"] = {
            "status": "failed",
            "error": str(exc)
        }

        return {
            "workflow_status": "failed",
            "project_id": project_id,
            "research_question": research_question,
            "stages": stages
        }

    if not selected_papers:
        return {
            "workflow_status": "failed",
            "project_id": project_id,
            "research_question": research_question,
            "message": (
                "Discovered papers could not be matched "
                "to their database records."
            ),
            "stages": stages
        }

   
    # --------------------------------------------------
    # 4. RETRIEVAL AGENT
    # --------------------------------------------------

    retrieval_results = []
    successful_paper_ids = []
    attempted_papers = 0
    retrieval_batches = 0

    try:
        # Continue through discovery-ranked candidates until
        # the requested number of successful retrievals is
        # reached or all discovered candidates are exhausted.
        #
        # The Retrieval Agent accepts at most 10 papers per call.

        while (
            attempted_papers < len(selected_papers)
            and len(successful_paper_ids) < max_retrieval_papers
        ):

            remaining_successes = (
                max_retrieval_papers - len(successful_paper_ids)
            )

            batch_size = min(
                10,
                remaining_successes,
                len(selected_papers) - attempted_papers
            )

            batch = selected_papers[
                attempted_papers:attempted_papers + batch_size
            ]

            if not batch:
                break

            retrieval_batch = retrieve_research_papers(
                papers=batch,
                project_id=project_id,
                max_papers=len(batch)
            )

            retrieval_batches += 1
            attempted_papers += len(batch)

            for item in retrieval_batch.get("results", []):

                retrieval_results.append(item)

                paper_id = item.get("paper_id")

                if (
                    item.get("status") == "completed"
                    and paper_id is not None
                    and paper_id not in successful_paper_ids
                ):
                    successful_paper_ids.append(paper_id)

        retrieval_result = {
            "agent": "Retrieval Agent",
            "status": (
                "completed" if successful_paper_ids
                else "failed"
            ),
            "total_processed": len(retrieval_results),
            "successful": len(successful_paper_ids),
            "failed": sum(
                1 for item in retrieval_results
                if item.get("status") == "failed"
            ),
            "skipped": sum(
                1 for item in retrieval_results
                if item.get("status") == "skipped"
            ),
            "attempted_papers": attempted_papers,
            "retrieval_batches": retrieval_batches,
            "results": retrieval_results
        }

        stages["retrieval"] = retrieval_result

    except Exception as exc:

        stages["retrieval"] = {
            "agent": "Retrieval Agent",
            "status": "failed",
            "error": str(exc),
            "total_processed": len(retrieval_results),
            "successful": len(successful_paper_ids),
            "results": retrieval_results
        }

        return {
            "workflow_status": "partially_completed",
            "project_id": project_id,
            "research_question": research_question,
            "message": "Retrieval encountered an error.",
            "stages": stages
        }

    if not successful_paper_ids:
        return {
            "workflow_status": "partially_completed",
            "project_id": project_id,
            "research_question": research_question,
            "message": (
                "No papers were successfully retrieved and indexed. "
                "Analysis and synthesis were not started."
            ),
            "stages": stages
        }

    # --------------------------------------------------
    # 5. ANALYSIS AGENT
    # --------------------------------------------------

    try:
        analysis_result = analyze_research(
            research_question=research_question,
            project_id=project_id,
            max_chunks=analysis_max_chunks,
            paper_ids=successful_paper_ids
        )

        stages["analysis"] = analysis_result

    except Exception as exc:
        stages["analysis"] = {
            "agent": "Analysis Agent",
            "status": "failed",
            "error": str(exc)
        }

    # Analysis is independent of comparative synthesis.
    # A non-completed analysis does not automatically stop synthesis.

    # --------------------------------------------------
    # 6. COMPARATIVE SYNTHESIS AGENT
    # --------------------------------------------------

    try:
        synthesis_result = compare_research_papers(
            research_question=research_question,
            project_id=project_id,
            paper_ids=successful_paper_ids,
            max_papers=synthesis_max_papers,
            max_chunks_per_paper=synthesis_max_chunks_per_paper
        )

        stages["comparative_synthesis"] = synthesis_result

    except Exception as exc:
        stages["comparative_synthesis"] = {
            "agent": "Comparative Synthesis Agent",
            "status": "failed",
            "error": str(exc)
        }

        return {
            "workflow_status": "partially_completed",
            "project_id": project_id,
            "research_question": research_question,
            "stages": stages
        }

    if synthesis_result.get("status") != "completed":
        return {
            "workflow_status": "partially_completed",
            "project_id": project_id,
            "research_question": research_question,
            "message": (
                "Comparative synthesis did not complete. "
                "Evidence verification was not started."
            ),
            "stages": stages
        }

    # --------------------------------------------------
    # 7. CITATION AND EVIDENCE VERIFICATION AGENT
    # --------------------------------------------------

    try:
        verification_result = verify_comparative_synthesis(
            synthesis_result=synthesis_result,
            db=db,
            persist=persist_verification
        )

        stages["verification"] = verification_result

    except Exception as exc:
        stages["verification"] = {
            "agent": "Citation & Evidence Verification Agent",
            "status": "failed",
            "error": str(exc)
        }

        return {
            "workflow_status": "partially_completed",
            "project_id": project_id,
            "research_question": research_question,
            "stages": stages
        }

    # --------------------------------------------------
    # FINAL WORKFLOW RESULT
    # --------------------------------------------------

    return {
        "workflow_status": "completed",
        "project_id": project_id,
        "research_question": research_question,
        "papers_discovered": len(discovered_papers),
        "papers_retrieved": len(successful_paper_ids),
        "verification_status": verification_result.get(
            "overall_status"
        ),
        "stages": stages
    }
