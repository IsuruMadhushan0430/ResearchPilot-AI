
import unittest
from unittest.mock import patch

from app.agents.comparative_synthesis_agent import (
    build_evidence_matches
)
from app.document_processing.embedding_generator import (
    embedding_generator
)


def make_evidence(
    evidence_id,
    paper_id,
    claim,
    category="limitation",
    origin="current_study"
):
    return {
        "evidence_id": evidence_id,
        "paper_id": paper_id,
        "paper_title": f"Paper {paper_id}",
        "category": category,
        "claim": claim,
        "evidence_quote": f"Original quotation for {evidence_id}",
        "evidence_origin": origin,
        "source_number": 1,
        "page_number": 2
    }


class TestEvidenceMatching(unittest.TestCase):

    def test_matches_evidence_from_different_papers(self):
        evidence = [
            make_evidence(
                "P1_E001", 1,
                "Small training datasets can reduce model accuracy."
            ),
            make_evidence(
                "P2_E001", 2,
                "Limited training samples can cause overfitting."
            )
        ]

        vectors = [
            [1.0, 0.0],
            [0.8, 0.6]
        ]

        with patch.object(
            embedding_generator,
            "generate_embeddings",
            return_value=vectors
        ):
            matches = build_evidence_matches(evidence)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["paper_ids"], [1, 2])
        self.assertEqual(
            matches[0]["similarity_score"],
            0.8
        )

        matched_ids = {
            item["evidence_id"]
            for item in matches[0]["evidence"]
        }

        self.assertEqual(
            matched_ids,
            {"P1_E001", "P2_E001"}
        )

    def test_same_paper_evidence_is_not_compared(self):
        evidence = [
            make_evidence("P1_E001", 1, "First claim."),
            make_evidence("P1_E002", 1, "Second claim.")
        ]

        with patch.object(
            embedding_generator,
            "generate_embeddings"
        ) as mock_embeddings:
            matches = build_evidence_matches(evidence)

        self.assertEqual(matches, [])
        mock_embeddings.assert_not_called()

    def test_multiple_paper_pairs_are_created(self):
        evidence = [
            make_evidence("P1_E001", 1, "Claim from paper one."),
            make_evidence("P2_E001", 2, "Claim from paper two."),
            make_evidence("P3_E001", 3, "Claim from paper three.")
        ]

        vectors = [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0]
        ]

        with patch.object(
            embedding_generator,
            "generate_embeddings",
            return_value=vectors
        ):
            matches = build_evidence_matches(
                evidence,
                top_k_per_paper_pair=1
            )

        self.assertEqual(len(matches), 3)

        paper_pairs = {
            tuple(match["paper_ids"])
            for match in matches
        }

        self.assertEqual(
            paper_pairs,
            {(1, 2), (1, 3), (2, 3)}
        )

    def test_original_evidence_provenance_is_preserved(self):
        evidence = [
            make_evidence(
                "P2_E005",
                2,
                "Insufficient industrial training samples cause overfitting.",
                origin="previous_study"
            ),
            make_evidence(
                "P5_E001",
                5,
                "Small training samples limit recognition performance.",
                origin="unclear"
            )
        ]

        vectors = [
            [1.0, 0.0],
            [0.9, 0.1]
        ]

        with patch.object(
            embedding_generator,
            "generate_embeddings",
            return_value=vectors
        ):
            matches = build_evidence_matches(evidence)

        self.assertEqual(len(matches), 1)

        matched_evidence = {
            item["evidence_id"]: item
            for item in matches[0]["evidence"]
        }

        self.assertEqual(
            matched_evidence["P2_E005"]["evidence_origin"],
            "previous_study"
        )

        self.assertEqual(
            matched_evidence["P5_E001"]["evidence_origin"],
            "unclear"
        )

        self.assertEqual(
            matched_evidence["P2_E005"]["evidence_quote"],
            "Original quotation for P2_E005"
        )

    def test_dimension_mismatch_raises_error(self):
        evidence = [
            make_evidence("P1_E001", 1, "First claim."),
            make_evidence("P2_E001", 2, "Second claim.")
        ]

        vectors = [
            [1.0, 0.0],
            [1.0, 0.0, 0.0]
        ]

        with patch.object(
            embedding_generator,
            "generate_embeddings",
            return_value=vectors
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Evidence embedding dimensions differ"
            ):
                build_evidence_matches(evidence)

    def test_empty_evidence_returns_empty_matches(self):
        with patch.object(
            embedding_generator,
            "generate_embeddings"
        ) as mock_embeddings:
            matches = build_evidence_matches([])

        self.assertEqual(matches, [])
        mock_embeddings.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
