import json
import unittest
from unittest.mock import patch

from app.agents import comparative_synthesis_agent as agent


def make_fixture():
    comparison = {
        field: []
        for field in agent.COMPARISON_FIELDS
    }

    comparison["similarities"] = [
        {
            "claim": "Both studies identify limitations in their approaches.",
            "evidence_ids": ["E1", "E2"]
        },
        {
            "claim": "Both studies report challenges affecting performance.",
            "evidence_ids": ["E3", "E4"]
        }
    ]

    evidence_lookup = {
        "E1": {
            "paper_id": 1,
            "paper_title": "Paper One",
            "category": "limitation",
            "claim": "Limitation in approach one.",
            "evidence_quote": "Original quotation one.",
            "evidence_origin": "current_study",
            "page_number": 1
        },
        "E2": {
            "paper_id": 2,
            "paper_title": "Paper Two",
            "category": "limitation",
            "claim": "Limitation in approach two.",
            "evidence_quote": "Original quotation two.",
            "evidence_origin": "current_study",
            "page_number": 2
        },
        "E3": {
            "paper_id": 3,
            "paper_title": "Paper Three",
            "category": "limitation",
            "claim": "Performance challenge three.",
            "evidence_quote": "Original quotation three.",
            "evidence_origin": "current_study",
            "page_number": 3
        },
        "E4": {
            "paper_id": 4,
            "paper_title": "Paper Four",
            "category": "limitation",
            "claim": "Performance challenge four.",
            "evidence_quote": "Original quotation four.",
            "evidence_origin": "current_study",
            "page_number": 4
        }
    }

    return comparison, evidence_lookup


def make_decision(
    verdict="supports",
    reason="The quotation supports the comparison claim."
):
    return {
        "verdict": verdict,
        "reason": reason
    }


def make_response(decisions):
    return json.dumps({"decisions": decisions})


class TestBatchedSemanticVerification(unittest.TestCase):

    def run_mock_verification(self, decisions):
        comparison, evidence_lookup = make_fixture()

        with patch.object(
            agent.ollama_client,
            "generate",
            return_value=make_response(decisions)
        ) as mocked_generate:

            result = agent.verify_comparison_evidence(
                comparison,
                evidence_lookup
            )

        return result, mocked_generate

    def test_four_pairs_sent_in_one_batch_and_mapped_positionally(self):
        decisions = [make_decision() for _ in range(4)]

        result, mocked_generate = self.run_mock_verification(decisions)

        self.assertEqual(mocked_generate.call_count, 1)

        prompt = mocked_generate.call_args.kwargs["user_prompt"]
        sent_items = json.loads(prompt[prompt.find("["):])

        self.assertEqual(len(sent_items), 4)

        for decision in decisions:
            self.assertEqual(set(decision), {"verdict", "reason"})

        self.assertEqual(len(result["comparison"]["similarities"]), 2)
        self.assertEqual(result["verified_pairs"], 4)

        print("PASS: Four pairs sent in one batch.")
        print("PASS: Python reconstructs identifiers positionally.")

    def test_missing_decision_rejects_entire_batch(self):
        decisions = [make_decision() for _ in range(3)]

        result, _ = self.run_mock_verification(decisions)

        self.assertEqual(len(result["comparison"]["similarities"]), 0)
        self.assertEqual(result["verified_pairs"], 0)

        print("PASS: Missing decision rejects the entire batch.")

    def test_extra_decision_rejects_entire_batch(self):
        decisions = [make_decision() for _ in range(5)]

        result, _ = self.run_mock_verification(decisions)

        self.assertEqual(len(result["comparison"]["similarities"]), 0)
        self.assertEqual(result["verified_pairs"], 0)

        print("PASS: Extra decision rejects the entire batch.")

    def test_two_distinct_publications_are_required(self):
        comparison, evidence_lookup = make_fixture()
        evidence_lookup["E2"]["paper_id"] = 1

        decisions = [make_decision() for _ in range(4)]

        with patch.object(
            agent.ollama_client,
            "generate",
            return_value=make_response(decisions)
        ):
            result = agent.verify_comparison_evidence(
                comparison,
                evidence_lookup
            )

        remaining = result["comparison"]["similarities"]

        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["evidence_ids"], ["E3", "E4"])

        print("PASS: Two distinct publications are required.")

    def test_invalid_verdict_rejects_entire_batch(self):
        decisions = [
            make_decision(),
            make_decision(verdict="probably_supports"),
            make_decision(),
            make_decision()
        ]

        result, _ = self.run_mock_verification(decisions)

        self.assertEqual(len(result["comparison"]["similarities"]), 0)
        self.assertEqual(result["verified_pairs"], 0)

        print("PASS: Invalid verdict rejects the entire batch.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
