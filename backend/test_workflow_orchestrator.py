
import unittest
from unittest.mock import patch, MagicMock

from app.agents import workflow_orchestrator as workflow


class TestResearchWorkflow(unittest.TestCase):

    def setUp(self):
        self.db = MagicMock()

        # Simulate an existing research project.
        self.db.query.return_value.filter.return_value.first.return_value = (
            MagicMock(id=1, title="Test Research Project")
        )

        self.discovered_papers = [
            {
                "title": "Test Research Paper",
                "doi": "10.1234/test.001",
                "publication_year": 2024
            }
        ]

        self.saved_papers = [
            {
                "paper_id": 101,
                "title": "Test Research Paper",
                "doi": "10.1234/test.001",
                "publication_year": 2024
            }
        ]

        self.planning_result = {
            "agent": "Planning Agent",
            "status": "completed",
            "plan": {
                "search_queries": ["test research query"]
            }
        }

        self.discovery_result = {
            "agent": "Discovery Agent",
            "status": "completed",
            "papers": self.discovered_papers
        }

        self.retrieval_result = {
            "agent": "Retrieval Agent",
            "status": "completed",
            "successful": 1,
            "failed": 0,
            "skipped": 0,
            "results": [
                {
                    "paper_id": 101,
                    "status": "completed",
                    "total_chunks": 10
                }
            ]
        }

        self.synthesis_result = {
            "agent": "Comparative Synthesis Agent",
            "status": "completed",
            "project_id": 1,
            "research_question": "How does the test system work?",
            "sources": [],
            "comparison": {}
        }

        self.verification_result = {
            "agent": "Citation & Evidence Verification Agent",
            "status": "completed",
            "overall_status": "needs_review",
            "summary": {
                "total_evidence_records": 0,
                "reports_persisted": 0
            }
        }

    def run_with_mocks(self, analysis_result):

        with (
            patch.object(
                workflow,
                "create_research_plan",
                return_value=self.planning_result
            ) as planning_mock,

            patch.object(
                workflow,
                "discover_research_papers",
                return_value=self.discovery_result
            ) as discovery_mock,

            patch.object(
                workflow,
                "save_papers_to_project",
                return_value={
                    "saved": 1,
                    "duplicates": 0,
                    "linked_to_project": 1
                }
            ) as storage_mock,

            patch.object(
                workflow,
                "get_project_papers_with_ids",
                return_value=self.saved_papers
            ),

            patch.object(
                workflow,
                "retrieve_research_papers",
                return_value=self.retrieval_result
            ) as retrieval_mock,

            patch.object(
                workflow,
                "analyze_research",
                return_value=analysis_result
            ) as analysis_mock,

            patch.object(
                workflow,
                "compare_research_papers",
                return_value=self.synthesis_result
            ) as synthesis_mock,

            patch.object(
                workflow,
                "verify_comparative_synthesis",
                return_value=self.verification_result
            ) as verification_mock
        ):

            result = workflow.run_research_workflow(
                research_question="How does the test system work?",
                project_id=1,
                db=self.db
            )

        return (
            result,
            planning_mock,
            discovery_mock,
            storage_mock,
            retrieval_mock,
            analysis_mock,
            synthesis_mock,
            verification_mock
        )

    def test_complete_workflow(self):

        analysis_result = {
            "agent": "Analysis Agent",
            "status": "completed",
            "analysis": {},
            "evidence_facts": [],
            "sources": []
        }

        (
            result,
            planning,
            discovery,
            storage,
            retrieval,
            analysis,
            synthesis,
            verification
        ) = self.run_with_mocks(analysis_result)

        self.assertEqual(result["workflow_status"], "completed")
        self.assertEqual(result["papers_discovered"], 1)
        self.assertEqual(result["papers_retrieved"], 1)

        planning.assert_called_once()
        discovery.assert_called_once()
        storage.assert_called_once()
        retrieval.assert_called_once()
        analysis.assert_called_once()
        synthesis.assert_called_once()
        verification.assert_called_once()

        self.assertEqual(
            synthesis.call_args.kwargs["paper_ids"],
            [101]
        )

        self.assertEqual(
            verification.call_args.kwargs["db"],
            self.db
        )

        print("\nPASS: Complete six-agent workflow.")

    def test_analysis_failure_does_not_stop_synthesis(self):

        analysis_result = {
            "agent": "Analysis Agent",
            "status": "no_verified_facts",
            "analysis": None,
            "sources": []
        }

        (
            result,
            planning,
            discovery,
            storage,
            retrieval,
            analysis,
            synthesis,
            verification
        ) = self.run_with_mocks(analysis_result)

        self.assertEqual(result["workflow_status"], "completed")

        self.assertEqual(
            result["stages"]["analysis"]["status"],
            "no_verified_facts"
        )

        synthesis.assert_called_once()
        verification.assert_called_once()

        print(
            "\nPASS: Synthesis and verification continue "
            "when analysis has no verified facts."
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
