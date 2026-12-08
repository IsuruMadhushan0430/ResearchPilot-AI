
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.database.session import get_db


class WorkflowAPITests(unittest.TestCase):

    def setUp(self):
        self.db = MagicMock()
        self.project = SimpleNamespace(
            id=1,
            title="ResearchPilot Test Project"
        )

        def override_get_db():
            yield self.db

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_workflow_endpoint_success(self):
        self.db.query.return_value.filter.return_value.first.return_value = (
            self.project
        )

        expected_result = {
            "status": "completed",
            "stages": {
                "planning": {"status": "completed"},
                "discovery": {"status": "completed"},
                "retrieval": {"status": "completed"},
                "analysis": {"status": "completed"},
                "synthesis": {"status": "completed"},
                "verification": {"status": "needs_review"}
            }
        }

        with patch(
            "app.api.workflow.run_research_workflow",
            return_value=expected_result
        ) as mock_workflow:

            response = self.client.post(
                "/api/research/1/run-workflow",
                json={
                    "research_question": (
                        "What deep learning techniques are used "
                        "for workplace safety monitoring?"
                    )
                }
            )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertTrue(data["success"])
        self.assertEqual(data["project_id"], 1)
        self.assertEqual(
            data["workflow"]["status"],
            "completed"
        )

        mock_workflow.assert_called_once()

        print("PASS: Workflow endpoint success")

    def test_project_not_found(self):
        self.db.query.return_value.filter.return_value.first.return_value = (
            None
        )

        with patch(
            "app.api.workflow.run_research_workflow"
        ) as mock_workflow:

            response = self.client.post(
                "/api/research/999/run-workflow",
                json={
                    "research_question": (
                        "What deep learning techniques are used "
                        "for workplace safety monitoring?"
                    )
                }
            )

        self.assertEqual(response.status_code, 404)
        mock_workflow.assert_not_called()

        print("PASS: Missing project handled correctly")

    def test_invalid_research_question(self):
        response = self.client.post(
            "/api/research/1/run-workflow",
            json={
                "research_question": "AI"
            }
        )

        self.assertEqual(response.status_code, 422)

        print("PASS: Invalid research question rejected")


if __name__ == "__main__":
    unittest.main(verbosity=2)
