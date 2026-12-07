
import json
import re
import time

from app.database.session import SessionLocal

from app.research.paper_storage import (
    get_project_papers_with_ids
)

from app.agents.analysis_agent import (
    analyze_research
)

from app.integrations.ollama_client import (
    ollama_client
)

from itertools import combinations

from app.document_processing.embedding_generator import (
    embedding_generator
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

COMPARISON_FIELDS = [
    "similarities",
    "differences",
    "results_comparison",
    "contradictions",
    "common_limitations",
    "cross_study_research_gaps",
    "overall_conclusion",
    "evidence_quality_notes"
]

MULTI_PAPER_FIELDS = {
    "similarities",
    "differences",
    "results_comparison",
    "contradictions",
    "common_limitations",
    "cross_study_research_gaps",
    "overall_conclusion"
}

SOURCE_PATTERN = re.compile(
    r"\[SOURCE\s+(\d+)\]",
    re.IGNORECASE
)


# --------------------------------------------------
# OLLAMA JSON OUTPUT SCHEMA
# --------------------------------------------------

def build_comparison_schema():

    claim_schema = {
        "type": "object",
        "properties": {
            "claim": {
                "type": "string"
            },
            "evidence_ids": {
                "type": "array",
                "items": {
                    "type": "string"
                }
            }
        },
        "required": [
            "claim",
            "evidence_ids"
        ],
        "additionalProperties": False
    }

    properties = {
        field: {
            "type": "array",
            "items": claim_schema
        }
        for field in COMPARISON_FIELDS
    }

    return {
        "type": "object",
        "properties": properties,
        "required": COMPARISON_FIELDS,
        "additionalProperties": False
    }


COMPARISON_OUTPUT_SCHEMA = build_comparison_schema()

# --------------------------------------------------
# SEMANTIC EVIDENCE VERIFICATION
# --------------------------------------------------

def build_semantic_verification_schema():

    return {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "verdict": {
                            "type": "string",
                            "enum": [
                                "supports",
                                "partially_supports",
                                "does_not_support",
                                "uncertain"
                            ]
                        },
                        "reason": {
                            "type": "string"
                        }
                    },
                    "required": [
                        "verdict",
                        "reason"
                    ],
                    "additionalProperties": False
                }
            }
        },
        "required": ["decisions"],
        "additionalProperties": False
    }


SEMANTIC_VERIFICATION_SCHEMA = build_semantic_verification_schema()

def print_comparison_stage_diagnostics(
    stage_name: str,
    comparison: dict,
    evidence_lookup: dict
) -> None:
    """Report claim and citation counts without changing results."""

    print(f"\n{'=' * 65}")
    print(f"COMPARISON DIAGNOSTICS: {stage_name}")
    print("=" * 65)

    for field in COMPARISON_FIELDS:

        claims = comparison.get(field, [])

        if not isinstance(claims, list):
            claims = []

        citation_count = 0
        multi_paper_claim_count = 0

        for item in claims:

            if not isinstance(item, dict):
                continue

            evidence_ids = item.get("evidence_ids", [])

            if not isinstance(evidence_ids, list):
                continue

            citation_count += len(evidence_ids)

            paper_ids = set()

            for evidence_id in evidence_ids:

                evidence = evidence_lookup.get(evidence_id)

                if evidence is None:
                    continue

                try:
                    paper_ids.add(int(evidence["paper_id"]))
                except (KeyError, TypeError, ValueError):
                    continue

            if len(paper_ids) >= 2:
                multi_paper_claim_count += 1

        print(
            f"{field}: "
            f"claims={len(claims)}, "
            f"citations={citation_count}, "
            f"multi-paper claims={multi_paper_claim_count}"
        )

    print("=" * 65)



def verify_comparison_evidence(
    comparison: dict,
    evidence_lookup: dict
) -> dict:
    """
    Independently verify whether each cited evidence record
    substantively supports its associated comparison claim.

    Only explicit 'supports' decisions are accepted.

    A claim must retain evidence from at least two
    distinct publications.
    """

    verification_items = []
    expected_pairs = set()

    # --------------------------------------------------
    # STEP 1: Collect proposed claim-evidence pairs
    # --------------------------------------------------

    for field in COMPARISON_FIELDS:

        claims = comparison.get(field, [])

        if not isinstance(claims, list):
            continue

        for claim_index, item in enumerate(claims):

            if not isinstance(item, dict):
                continue

            claim_text = item.get("claim")

            evidence_ids = item.get("evidence_ids", [])

            if not isinstance(claim_text, str):
                continue

            if not isinstance(evidence_ids, list):
                continue

            for evidence_id in evidence_ids:

                if not isinstance(evidence_id, str):
                    continue

                evidence = evidence_lookup.get(evidence_id)

                if not evidence:
                    continue

                pair = (
                    field,
                    claim_index,
                    evidence_id
                )

                if pair in expected_pairs:
                    continue

                expected_pairs.add(pair)

                verification_items.append({
                    "field": field,
                    "claim_index": claim_index,
                    "evidence_id": evidence_id,
                    "paper_id": evidence.get("paper_id"),
                    "paper_title": evidence.get("paper_title"),
                    "comparison_claim": claim_text,
                    "category": evidence.get("category"),
                    "extracted_claim": evidence.get("claim"),
                    "original_evidence_quote": evidence.get(
                        "evidence_quote",
                        ""
                    ),
                    "evidence_origin": evidence.get(
                        "evidence_origin",
                        "unclear"
                    ),
                    "page_number": evidence.get("page_number")
                })
    # --------------------------------------------------
    # STEP 2: Nothing to verify
    # --------------------------------------------------

    if not verification_items:

        return {
            "success": True,
            "comparison": {
                field: []
                for field in COMPARISON_FIELDS
            },
            "verified_pairs": 0,
            "rejected_pairs": 0
        }

    # --------------------------------------------------
    # STEP 3: Ask Ollama for semantic verification
    # --------------------------------------------------

    system_prompt = """
You are an independent academic evidence verification system.

Your task is to decide whether ONE original evidence quotation
supports its associated comparison claim.

THE MOST IMPORTANT RULE:

Judge the original_evidence_quote directly against
the comparison_claim.

The original_evidence_quote is the primary evidence.
The extracted_claim is supplementary metadata only.

Do not substitute the extracted_claim for the original quotation.
Do not use paper titles, categories, or general knowledge
to establish support.

VERDICT DEFINITIONS:

1. supports:
   The original quotation directly and substantively establishes
   the complete comparison claim.

2. partially_supports:
   The quotation establishes a meaningful part of the claim,
   but another meaningful part remains unsupported.

3. does_not_support:
   The quotation does not establish the claim, or discusses
   a different underlying concept.

4. uncertain:
   The quotation is too ambiguous or incomplete to decide.

IMPORTANT SEMANTIC EQUIVALENCE RULE:

Different wording does not mean different meaning.

Do not require the original quotation to contain the exact
words used in the comparison claim.

For example:

Comparison claim:
"Insufficient training data is a limitation."

Original quotation:
"The small size of the training dataset limited the model's
ability to recognize several unsafe behaviours."

Verdict: supports.

Reason:
"Limited training data directly establishes the underlying limitation."

Another example:

Comparison claim:
"Data privacy and security are significant challenges."

Original quotation:
"Ensuring data privacy and security during data sharing
and storage remains a significant challenge."

Verdict: supports.

Reason:
"The quotation explicitly identifies privacy and security challenges."

IMPORTANT NEGATIVE EXAMPLE:

Comparison claim:
"Data privacy and security are significant challenges."

Original quotation:
"The limited number of training examples resulted
in reduced model accuracy."

Verdict: does_not_support.

Reason:
"The quotation discusses training data, not privacy or security."

LIMITATION RULES:

- A quotation can establish a limitation without using
  the exact word "limitation".
- A quotation describing a problem, constraint, drawback,
  or challenge can support a limitation claim when it
  establishes the same underlying problem.
- Different consequences of the same underlying problem
  do not automatically make the limitations different.
- However, unrelated problems must never be treated
  as equivalent.
- Do not infer a problem that the quotation does not establish.

COMPOUND CLAIM RULE:

If a claim contains multiple meaningful statements,
the quotation must establish all of them to receive supports.

Use partially_supports only if a meaningful part is established
and another meaningful part is not established.

EVALUATION RULES:

1. Evaluate every evidence record independently.
2. Compare the exact comparison_claim with the exact
   original_evidence_quote.
3. Matching topics do not establish semantic support.
4. Matching evidence categories do not establish support.
5. Do not infer missing information.
6. Do not use general knowledge.
7. Do not accept a quotation merely because it is related
   to the same broad research topic.
8. Do not require exact lexical matching.
9. Do not use extracted_claim as a replacement for
   the original quotation.
10. Be strict, but recognize genuine semantic equivalence.

OUTPUT RULES:

Return exactly one decision for each supplied evidence record.

Each decision must contain only:
- verdict
- reason

The decisions must preserve the exact input order.

Do not return identifiers, paper IDs, claim indexes,
field names, or additional properties.

Allowed verdicts:
- supports
- partially_supports
- does_not_support
- uncertain

Do not omit decisions.
Do not combine evidence records.
"""
    # --------------------------------------------------
    # STEP 3: Verify evidence in small batches
    # --------------------------------------------------

    BATCH_SIZE = 4

    batches = [
        verification_items[index:index + BATCH_SIZE]
        for index in range(0, len(verification_items), BATCH_SIZE)
    ]

    decisions = []

    print(
        f"\nRunning semantic verification in "
        f"{len(batches)} batches..."
    )

    for batch_number, batch in enumerate(batches, start=1):

        print(
            f"\nVerification batch {batch_number}/{len(batches)} "
            f"({len(batch)} evidence pairs)"
        )

        batch_prompt = (
            "Independently verify every evidence record below.\n\n"

            "Each record contains:\n"
            "- comparison_claim: the statement being evaluated\n"
            "- original_evidence_quote: the primary evidence\n"
            "- extracted_claim: supplementary metadata only\n\n"

            "Compare comparison_claim directly with "
            "original_evidence_quote.\n\n"

            "Important calibration:\n"
            "A quotation explicitly describing data privacy and "
            "security as a significant challenge SUPPORTS a claim "
            "that data privacy and security are significant challenges.\n\n"

            "A quotation describing insufficient training samples "
            "and reduced accuracy does NOT support a claim about "
            "data privacy and security.\n\n"

            "Do not require exact wording when the underlying meaning "
            "is clearly established.\n\n"

            "Return exactly one decision per record, in the same order.\n"
            "Each decision must contain only verdict and reason.\n"
            "Keep each reason concise, maximum 15 words.\n\n"

            "EVIDENCE RECORDS:\n"

            + json.dumps(
                batch,
                ensure_ascii=False,
                indent=2
            )
        )

        print("\n" + "=" * 70)
        print("DEBUG: EXACT VERIFICATION BATCH SENT TO OLLAMA")
        print("=" * 70)

        for index, record in enumerate(batch, start=1):
            print(f"\nRECORD {index}")
            print("Field:", record.get("field"))
            print("Evidence ID:", record.get("evidence_id"))
            print("Comparison claim:", record.get("comparison_claim"))
            print("Original evidence quote:", record.get("original_evidence_quote"))
            print("Extracted claim:", record.get("extracted_claim"))
            print("Paper ID:", record.get("paper_id"))

        print("=" * 70)

        try:

            print("\nDEBUG: EXACT PROMPTS SENT TO OLLAMA")
            print("\nSYSTEM PROMPT:")
            print(system_prompt)
            print("\nUSER PROMPT:")
            print(batch_prompt)
            print("=" * 70)

            raw_response = ollama_client.generate(
                system_prompt=system_prompt,
                user_prompt=batch_prompt,
                output_format=SEMANTIC_VERIFICATION_SCHEMA
            )

            print("\nRAW SEMANTIC VERIFIER RESPONSE:")
            print(raw_response)

            parsed_response = parse_json_response(raw_response)

            batch_decisions = parsed_response.get("decisions")

            if not isinstance(batch_decisions, list):

                raise ValueError(
                    "Batch returned no valid decisions list."
                )

            # Every evidence pair must receive exactly one decision.
            if len(batch_decisions) != len(batch):

                raise ValueError(
                    f"Expected {len(batch)} decisions, "
                    f"received {len(batch_decisions)}. "
                    "Rejecting the entire batch."
                )

            allowed_verdicts = {
                "supports",
                "partially_supports",
                "does_not_support",
                "uncertain"
            }

            mapped_decisions = []

            for original_item, model_decision in zip(
                batch,
                batch_decisions
            ):

                if not isinstance(model_decision, dict):

                    raise ValueError(
                        "A batch decision is not a valid object."
                    )

                verdict = model_decision.get("verdict")
                reason = model_decision.get("reason")

                if (
                    not isinstance(verdict, str)
                    or verdict.strip().lower() not in allowed_verdicts
                    or not isinstance(reason, str)
                    or not reason.strip()
                ):

                    raise ValueError(
                        "A batch decision contains an invalid "
                        "verdict or reason."
                    )

                # Python supplies the original identifiers.
                # Ollama never generates or modifies them.
                mapped_decisions.append({

                    "field": original_item["field"],

                    "claim_index": original_item["claim_index"],

                    "evidence_id": (
                        original_item["evidence_id"]
                    ),

                    "verdict": verdict.strip().lower(),

                    "reason": reason.strip()
                })

            decisions.extend(mapped_decisions)

            print(
                f"Valid positional decisions received: "
                f"{len(mapped_decisions)}/{len(batch)}"
            )

        except Exception as error:

            # Fail closed: the entire failed batch remains unverified.
            print(
                f"Verification batch {batch_number} failed: {error}"
            )
    # --------------------------------------------------
    # STEP 4: Validate verifier decisions
    # --------------------------------------------------
    print("\nEXPECTED CLAIM-EVIDENCE PAIRS:")
    for pair in sorted(expected_pairs):
        print(pair)

    print("\nPARSED VERIFIER DECISIONS:")
    for decision in decisions:
        print(decision)
    decision_lookup = {}

    for decision in decisions:

        if not isinstance(decision, dict):
            continue

        field = decision.get("field")
        claim_index = decision.get("claim_index")
        evidence_id = decision.get("evidence_id")
        verdict = decision.get("verdict")

        if not isinstance(field, str):
            continue

        if not isinstance(claim_index, int):
            continue

        if isinstance(claim_index, bool):
            continue

        if not isinstance(evidence_id, str):
            continue

        if not isinstance(verdict, str):
            continue

        pair = (
            field,
            claim_index,
            evidence_id
        )

        # Ignore invented or unexpected pairs.
        if pair not in expected_pairs:
            continue

        # Duplicate decisions are ambiguous.
        # They must not result in automatic approval.
        if pair in decision_lookup:

            decision_lookup[pair] = "invalid"

            continue

        decision_lookup[pair] = verdict.strip().lower()

    # --------------------------------------------------
    # STEP 5: Keep only explicitly supported citations
    # --------------------------------------------------

    verified_comparison = {
        field: []
        for field in COMPARISON_FIELDS
    }

    verified_pairs = 0
    rejected_pairs = 0

    for field in COMPARISON_FIELDS:

        claims = comparison.get(field, [])

        if not isinstance(claims, list):
            continue

        for claim_index, item in enumerate(claims):

            if not isinstance(item, dict):
                continue

            original_ids = item.get("evidence_ids", [])

            if not isinstance(original_ids, list):
                continue

            supported_ids = []

            supported_paper_ids = set()

            for evidence_id in original_ids:

                pair = (
                    field,
                    claim_index,
                    evidence_id
                )

                verdict = decision_lookup.get(pair)

                evidence = evidence_lookup.get(evidence_id)

                if (
                    verdict == "supports"
                    and evidence is not None
                ):

                    try:
                        paper_id = int(
                            evidence.get("paper_id")
                        )
                    except (TypeError, ValueError):
                        rejected_pairs += 1
                        continue

                    supported_ids.append(evidence_id)

                    supported_paper_ids.add(paper_id)

                    verified_pairs += 1

                else:

                    rejected_pairs += 1

            # Every multi-paper comparison claim requires
            # support from at least two distinct publications.
            if (
                field in MULTI_PAPER_FIELDS
                and len(supported_paper_ids) < 2
            ):

                continue

            if not supported_ids:
                continue

            verified_claim = dict(item)

            verified_claim["evidence_ids"] = supported_ids

            verified_comparison[field].append(
                verified_claim
            )

    print(
        "\nSEMANTIC VERIFICATION RESULTS:"
    )

    print(
        f"Accepted evidence citations: {verified_pairs}"
    )

    print(
        f"Rejected evidence citations: {rejected_pairs}"
    )

    for field in COMPARISON_FIELDS:

        original_count = len(
            comparison.get(field, [])
        ) if isinstance(
            comparison.get(field, []), list
        ) else 0

        verified_count = len(
            verified_comparison[field]
        )

        if original_count != verified_count:

            print(
                f"{field}: "
                f"{original_count} -> {verified_count} claims"
            )

    return {
        "success": True,
        "comparison": verified_comparison,
        "verified_pairs": verified_pairs,
        "rejected_pairs": rejected_pairs
    }

# --------------------------------------------------
# JSON RESPONSE PARSER
# --------------------------------------------------

def parse_json_response(response: str) -> dict:
    """
    Parse JSON returned by Ollama.
    Also handles responses surrounded by Markdown fences.
    """

    if not response:
        raise ValueError("Ollama returned an empty response.")

    cleaned = response.strip()

    if cleaned.startswith("```"):

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned
        )

    try:
        result = json.loads(cleaned)

    except json.JSONDecodeError:

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "Ollama did not return valid JSON."
            )

        result = json.loads(cleaned[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError(
            "Comparative response must be a JSON object."
        )

    return result


# --------------------------------------------------
# EXTRACT PAPER-LEVEL VERIFIED EVIDENCE
# --------------------------------------------------


def extract_paper_evidence(
    paper: dict,
    analysis_result: dict
) -> list[dict]:
    """
    Convert verified Analysis Agent facts into
    independently traceable paper-level evidence.

    Preserve evidence origin and validate every
    source against the corresponding publication.
    """

    paper_id = int(paper["paper_id"])

    sources = analysis_result.get("sources") or []
    facts = analysis_result.get("evidence_facts") or []

    source_lookup = {}

    for index, source in enumerate(sources, start=1):
        source_number = int(
            source.get("source_number", index)
        )

        source_lookup[source_number] = source

    evidence_records = []
    seen = set()

    for fact in facts:

        if not isinstance(fact, dict):
            continue

        category = fact.get("category")
        claim = fact.get("claim")
        source_number = fact.get("source_number")

        if not isinstance(claim, str) or not claim.strip():
            continue

        if not source_number:
            continue

        try:
            source_number = int(source_number)
        except (TypeError, ValueError):
            continue

        source = source_lookup.get(source_number)

        if not source:
            continue

        try:
            source_paper_id = int(source.get("paper_id"))
        except (TypeError, ValueError):
            continue

        # Evidence must belong to the publication
        # currently being analyzed.
        if source_paper_id != paper_id:
            continue

        duplicate_key = (
            category,
            claim.lower().strip(),
            source_number
        )

        if duplicate_key in seen:
            continue

        seen.add(duplicate_key)

        evidence_id = (
            f"P{paper_id}_E{len(evidence_records) + 1:03d}"
        )

        evidence_records.append({
            "evidence_id": evidence_id,
            "paper_id": paper_id,
            "paper_title": paper["title"],
            "publication_year": paper.get(
                "publication_year"
            ),
            "category": category,
            "claim": claim.strip(),
            "evidence_quote": fact.get(
                "evidence_quote",
                ""
            ).strip(),
            "evidence_origin": fact.get(
                "evidence_origin",
                "unclear"
            ),
            "source_number": source_number,
            "page_number": source.get("page_number"),
            "similarity_score": source.get(
                "similarity_score"
            )
        })

    return evidence_records


def build_evidence_matches(
    evidence: list[dict],
    top_k_per_paper_pair: int = 3
) -> list[dict]:
    """
    Identify potentially related evidence records
    from different independent publications.

    BGE cosine similarity is used only for candidate
    ranking. It does not establish evidential support.
    """

    if not evidence or len(evidence) < 2:
        return []

    if top_k_per_paper_pair < 1:
        raise ValueError(
            "top_k_per_paper_pair must be at least 1."
        )

    valid_evidence = []

    for item in evidence:

        if not isinstance(item, dict):
            continue

        claim = str(item.get("claim") or "").strip()

        if not claim:
            continue

        try:
            paper_id = int(item["paper_id"])
        except (KeyError, TypeError, ValueError):
            continue

        # Preserve the original record.
        valid_evidence.append({
            **item,
            "paper_id": paper_id
        })

    if len(valid_evidence) < 2:
        return []

    # At least two independent publications are required.
    unique_paper_ids = {
        item["paper_id"]
        for item in valid_evidence
    }

    if len(unique_paper_ids) < 2:
        return []

    # Build semantic representations using both
    # the extracted claim and its original quotation.
    texts = []

    for item in valid_evidence:

        claim = item["claim"]

        quote = str(
            item.get("evidence_quote") or ""
        ).strip()

        text = (
            f"Evidence claim: {claim}\n"
            f"Original evidence: {quote}"
        )

        texts.append(text)

    embeddings = embedding_generator.generate_embeddings(
        texts,
        batch_size=16
    )

    if len(embeddings) != len(valid_evidence):
        raise ValueError(
            "Embedding count does not match evidence count."
        )

    # Group evidence by independent publication.
    evidence_by_paper = {}

    for index, item in enumerate(valid_evidence):

        evidence_by_paper.setdefault(
            item["paper_id"],
            []
        ).append({
            "record": item,
            "embedding": embeddings[index]
        })

    paper_ids = sorted(evidence_by_paper.keys())

    if len(paper_ids) < 2:
        return []

    matches = []

    # Only compare evidence belonging to different papers.
    for paper_id_a, paper_id_b in combinations(
        paper_ids,
        2
    ):

        candidate_pairs = []

        records_a = evidence_by_paper[paper_id_a]
        records_b = evidence_by_paper[paper_id_b]

        for record_a in records_a:

            for record_b in records_b:

                vector_a = record_a["embedding"]
                vector_b = record_b["embedding"]

                # Check dimensions before calculating similarity.
                if len(vector_a) != len(vector_b):
                    raise ValueError(
                        "Evidence embedding dimensions differ."
                    )

                # Embeddings are normalized by the existing
                # EmbeddingGenerator, so dot product gives
                # cosine similarity.
                similarity = sum(
                    float(a) * float(b)
                    for a, b in zip(vector_a, vector_b)
                )
                candidate_pairs.append({
                    "similarity_score": round(
                        max(-1.0, min(1.0, similarity)),
                        4
                    ),
                    "evidence_a": record_a["record"],
                    "evidence_b": record_b["record"]
                })

        # Rank candidates without treating any score
        # as proof of semantic equivalence.
        candidate_pairs.sort(
            key=lambda item: item["similarity_score"],
            reverse=True
        )

        for candidate in candidate_pairs[
            :top_k_per_paper_pair
        ]:

            item_a = candidate["evidence_a"]
            item_b = candidate["evidence_b"]

            matches.append({
                "paper_ids": [
                    paper_id_a,
                    paper_id_b
                ],
                "similarity_score": (
                    candidate["similarity_score"]
                ),
                "evidence": [
                    {
                        "evidence_id": item_a["evidence_id"],
                        "paper_id": item_a["paper_id"],
                        "category": item_a.get("category"),
                        "claim": item_a["claim"],
                        "evidence_quote": item_a.get(
                            "evidence_quote",
                            ""
                        ),
                        "evidence_origin": item_a.get(
                            "evidence_origin",
                            "unclear"
                        )
                    },
                    {
                        "evidence_id": item_b["evidence_id"],
                        "paper_id": item_b["paper_id"],
                        "category": item_b.get("category"),
                        "claim": item_b["claim"],
                        "evidence_quote": item_b.get(
                            "evidence_quote",
                            ""
                        ),
                        "evidence_origin": item_b.get(
                            "evidence_origin",
                            "unclear"
                        )
                    }
                ]
            })

    return matches

# --------------------------------------------------
# BUILD COMPARATIVE PROMPT
# --------------------------------------------------


def build_comparison_prompt(
    research_question: str,
    papers: list[dict],
    evidence: list[dict],
    evidence_matches: list[dict] | None = None
) -> str:

    compact_papers = []

    for paper in papers:

        compact_papers.append({
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "authors": paper.get("authors"),
            "publication_year": paper.get(
                "publication_year"
            ),
            "abstract": (
                paper.get("abstract") or ""
            )[:500]
        })

    # Organize evidence by independent publication.
    # This makes it easier for Ollama to compare the
    # actual evidence from one paper against another.
    evidence_by_paper = []

    for paper in compact_papers:

        paper_id = int(paper["paper_id"])

        paper_evidence = [
            {
                "evidence_id": item["evidence_id"],
                "category": item.get("category"),
                "claim": item.get("claim"),
                "evidence_quote": item.get(
                    "evidence_quote",
                    ""
                ),
                "evidence_origin": item.get(
                    "evidence_origin",
                    "unclear"
                ),
                "source": item.get("source"),
                "page_number": item.get("page_number")
            }
            for item in evidence
            if int(item["paper_id"]) == paper_id
        ]

        evidence_by_paper.append({
            "paper_id": paper_id,
            "paper_title": paper["title"],
            "evidence": paper_evidence
        })

    evidence_matches = evidence_matches or []

    return f"""
You are an academic comparative research synthesis assistant.

Your task is to compare independent research publications
using only their verified evidence.

RESEARCH QUESTION:
{research_question}

INDEPENDENT PUBLICATIONS:
{json.dumps(compact_papers, ensure_ascii=False)}

VERIFIED EVIDENCE GROUPED BY PUBLICATION:
{json.dumps(evidence_by_paper, ensure_ascii=False)}

POTENTIAL CROSS-PUBLICATION EVIDENCE MATCHES:
{json.dumps(evidence_matches, ensure_ascii=False)}

IMPORTANT:
These matches are ranked using embedding similarity.

They are candidate relationships only, NOT verified
semantic equivalence or proof of a shared finding.

Read the original claims and quotations independently.

Reject candidates that do not support the same
specific concept.

Never use similarity scores as evidence citations.
Always cite the original evidence IDs.

==================================================
IMPORTANT: ANALYZE THE EVIDENCE BEFORE WRITING CLAIMS
==================================================

Follow this procedure internally:

STEP 1:
Read the evidence from each publication independently.

STEP 2:
Identify the actual research methods, technical approaches,
results, limitations and research gaps explicitly supported
by each publication.

STEP 3:
Compare evidence from different publications.

STEP 4:
Generate a comparative claim only when the actual content
of the cited evidence supports that exact claim.

STEP 5:
Check every evidence ID before returning the final JSON.

STEP 6: SELECT EVIDENCE BY SEMANTIC RELEVANCE.

Before generating any comparative claim, independently
evaluate candidate evidence records from each publication.

For every candidate evidence record:

- Read its extracted claim.
- Read its original evidence quotation.
- Identify the exact concept it establishes.
- Determine whether that concept directly supports
  the proposed comparative statement.

Evidence selection must be based on meaning, not position,
evidence ID, category similarity or keyword overlap.

IMPORTANT EXAMPLE:

A statement about a limited number of published studies
does NOT support a statement about insufficient training
samples or model overfitting.

A statement about insufficient training samples and
overfitting DOES support a statement about training-data
limitations.

A statement about sensor failure does NOT support a
statement about data privacy.

Never select an evidence ID merely because it belongs
to the same category as another selected record.

For COMMON LIMITATIONS:

1. Identify the narrowest meaningful limitation concept
   genuinely shared by at least two independent papers.

2. Compare the actual meaning of the original evidence
   quotations, not merely their wording.

3. When limitations overlap, identify only their shared
   core concept.

4. Write the claim using only information explicitly
   supported by every cited publication.

5. Exclude paper-specific causes, consequences, metrics
   and explanatory details unless every cited paper
   independently supports them.

6. Example:
   - Paper A: insufficient training samples cause
     overfitting and reduced model accuracy.
   - Paper B: limited training data prevents recognition
     of some unsafe behaviours.
   - Valid shared concept: limited training data.
   - Invalid shared claim: both papers demonstrate
     overfitting and reduced accuracy.

7. Keep paper-specific details out of shared claims.

8. If no meaningful shared limitation is explicitly
   supported by at least two independent publications,
   do not generate a claim.

For DIFFERENCES:

Identify the specific characteristic being compared.
Select evidence that establishes the corresponding
characteristic in each publication.

For RESULTS COMPARISON:

Select only evidence describing comparable experimental
results, metrics and conditions.

For CROSS-STUDY RESEARCH GAPS:

Select only evidence that explicitly establishes
the same research gap in at least two publications.

Never substitute a loosely related evidence record
when a directly relevant record is unavailable.

If no suitable evidence exists, return an empty array.

Do not generate a comparison simply because two evidence
records have the same category.

The actual meaning of the evidence must support the claim.

==================================================
COMPARATIVE ANALYSIS REQUIREMENTS
==================================================

1. SIMILARITIES

Identify genuinely shared research characteristics.

Examples include:
- Similar technical methods.
- Similar model architectures.
- Similar research objectives.
- Similar experimental approaches.
- Similar reported findings.

Both publications must explicitly provide evidence
for the particular similarity being claimed.

Do not infer a similarity from broad or generic statements.

2. DIFFERENCES

Identify genuine differences between publications.

Examples include:
- Different algorithms or model architectures.
- Different datasets.
- Different research methodologies.
- Different applications.
- Different experimental conditions.

Each side of a difference must be supported by evidence
from its respective publication.

Do not claim that two publications use different techniques
unless the cited evidence identifies the techniques
used by both publications.

3. RESULTS COMPARISON

Compare experimentally reported results only when
sufficient comparable information exists.

Check:
- Whether the results concern the same task.
- Whether the evaluation metrics are comparable.
- Whether the experimental conditions are comparable.
- Whether the results belong to the publications
  being compared.

Do not compare unrelated accuracy, precision, recall,
F1 or mAP values as if they were equivalent.

Use current_study evidence for direct experimental
comparisons.

4. CONTRADICTIONS

Identify contradictions only when publications report
genuinely conflicting findings about comparable questions,
tasks or conditions.

Different numerical results alone do not establish
a contradiction.

5. COMMON LIMITATIONS

A shared limitation must be supported by limitation
evidence from at least two independent papers.

The comparative claim must express only the common
concept supported by every cited paper.

Do not include paper-specific consequences or details
unless every cited paper supports them.

6. CROSS-STUDY RESEARCH GAPS

Identify research gaps supported by research_gap evidence
from at least two independent publications.

Do not infer a research gap from the absence of information.

7. OVERALL CONCLUSION

Provide a concise answer to the research question
based on the verified evidence across publications.

Do not introduce new findings.

Do not combine unrelated claims into one conclusion.

Do not claim that all publications share a characteristic
unless the evidence supports that statement.

8. EVIDENCE QUALITY NOTES

Return an empty array for evidence_quality_notes.

Evidence quality notes are generated separately
using deterministic Python calculations.

==================================================
STRICT EVIDENCE RULES
==================================================

- Use only the supplied evidence IDs.
- Never invent evidence IDs, publications or findings.
- Every comparative claim must cite evidence from
  at least two different paper IDs.
- Multiple evidence records from one paper are not
  independent publications.
- The actual claim text must support the statement.
- Matching evidence categories alone are insufficient.
- Never cite a technical approach record to support
  a claim about a specific dataset unless that record
  actually identifies that dataset.
- Never cite a limitation record to support a technical
  approach claim.
- Never cite a research gap record to support a reported
  experimental result.
- Technical approach claims require technical_approach,
  methodology or supporting_approach evidence.
- Results claims require reported_result or main_finding
  evidence.
- Limitation claims require limitation evidence.
- Research gap claims require research_gap evidence.
- Respect evidence_origin:
  current_study means the paper's own work.
  previous_study means findings from earlier publications
  cited by that paper.
  unclear means attribution could not be established.
- Never present previous_study findings as experiments
  conducted by the current paper's authors.
- Do not treat unclear-origin findings as verified
  current-study experiments.
- Do not generate unsupported numerical comparisons.
- Do not infer missing methods, results or limitations.
- Do not generate a claim just to fill an empty category.
- If evidence is insufficient, return an empty array.
- Each claim must contain ONE main academic statement.
- Keep claims concise and academically written.
- Every cited evidence record must support the exact claim.

==================================================
FINAL VALIDATION BEFORE RETURNING JSON
==================================================

For every generated claim:

1. Check the meaning of the claim.
2. Read every cited evidence statement.
3. Confirm that each citation supports the claim.
4. Confirm that at least two independent papers
   support the comparison.
5. Remove unrelated citations.
6. If the remaining evidence is insufficient,
   remove the entire claim.
7. Never invent additional evidence to replace
   removed citations.

Return JSON matching the requested schema exactly.
"""

# --------------------------------------------------
# VALIDATE COMPARATIVE CLAIMS
# --------------------------------------------------


# --------------------------------------------------
# DETECT THE MEANING OF COMPARATIVE CLAIMS
# --------------------------------------------------

CLAIM_INTENT_PATTERNS = {
    "technical_approach": re.compile(
        r"\b("
        r"deep learning|machine learning|"
        r"object detection|object recognition|"
        r"segmentation|classification|"
        r"YOLO|CNN|R-CNN|transformer|"
        r"convolutional|neural network|"
        r"algorithm|architecture|framework|"
        r"methodology|methodologies|"
        r"technical approach|"
        r"technique|techniques|"
        r"approach|approaches|"
        r"employ|employs|employed|"
        r"utilize|utilizes|utilized|"
        r"apply|applies|applied|"
        r"based on|"
        r"uses|use|using"
        r")\b",
        re.IGNORECASE
    ),

    "reported_result": re.compile(
        r"\b("
        r"reported results?|"
        r"performance|"
        r"accuracy|precision|recall|"
        r"F1|mAP|FPS|"
        r"achieved|outperformed|"
        r"higher|lower|"
        r"improved|improvement|"
        r"increased|decreased|"
        r"score|scores|"
        r"evaluation metrics?|"
        r"success rate"
        r")\b",
        re.IGNORECASE
    ),

    "limitation": re.compile(
        r"\b("
        r"limitations?|"
        r"challenges?|"
        r"drawbacks?|"
        r"weaknesses?|"
        r"constraints?|"
        r"shortcomings?|"
        r"insufficient|"
        r"lack of data|"
        r"limited dataset|"
        r"small sample|"
        r"overfitting|"
        r"data privacy|"
        r"data noise|"
        r"labeling errors?|"
        r"labelling errors?|"
        r"poor generalization|"
        r"sensor failure|"
        r"data silos"
        r")\b",
        re.IGNORECASE
    ),

    "research_gap": re.compile(
        r"\b("
        r"research gaps?|"
        r"underexplored|"
        r"unexplored|"
        r"limited attention|"
        r"few studies|"
        r"little research|"
        r"future research|"
        r"future work|"
        r"research needs?"
        r")\b",
        re.IGNORECASE
    )
}


def detect_claim_intents(claim: str) -> set[str]:
    """
    Detect the research concepts discussed in a claim.

    This is a deterministic category-relevance check,
    not a substitute for full semantic verification.
    """

    detected = set()

    for category, pattern in CLAIM_INTENT_PATTERNS.items():

        if pattern.search(claim):
            detected.add(category)

    return detected


# --------------------------------------------------
# VALIDATE COMPARATIVE CLAIMS
# --------------------------------------------------

def validate_comparison(
    comparison: dict,
    evidence_lookup: dict
) -> tuple[dict, list[str]]:
    """
    Validate comparative claims using:

    1. Valid evidence IDs.
    2. Field-specific evidence categories.
    3. Claim-intent category relevance.
    4. Independent paper coverage.
    5. Evidence origin for direct result comparisons.

    Claims combining unsupported research concepts
    are rejected instead of receiving misleading citations.
    """

    validated = {}
    errors = []

    def normalize_category(value):

        if not isinstance(value, str):
            return ""

        category = (
            value.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        aliases = {
            "reported_results": "reported_result",
            "main_findings": "main_finding",
            "research_gaps": "research_gap",
            "technical_approaches": "technical_approach",
            "methodologies": "methodology",
            "limitations": "limitation"
        }

        return aliases.get(category, category)

    # Categories allowed by each output field.
    allowed_categories = {
        "similarities": {
            "technical_approach",
            "methodology",
            "supporting_approach",
            "reported_result",
            "main_finding",
            "limitation",
            "research_gap"
        },

        "differences": {
            "technical_approach",
            "methodology",
            "supporting_approach",
            "reported_result"
        },

        "results_comparison": {
            "reported_result"
        },

        "contradictions": {
            "reported_result"
        },

        "common_limitations": {
            "limitation"
        },

        "cross_study_research_gaps": {
            "research_gap"
        },

        "overall_conclusion": {
            "technical_approach",
            "methodology",
            "supporting_approach",
            "reported_result",
            "main_finding",
            "limitation",
            "research_gap"
        },

        "evidence_quality_notes": {
            "technical_approach",
            "methodology",
            "supporting_approach",
            "reported_result",
            "main_finding",
            "limitation",
            "research_gap"
        }
    }

    # Direct experimental comparisons require
    # evidence from the papers' own studies.
    current_study_only_fields = {
        "results_comparison",
        "contradictions"
    }

    # Some fields always require a specific category,
    # regardless of the words used in the generated claim.
    mandatory_categories = {
        "results_comparison": {"reported_result"},
        "contradictions": {"reported_result"},
        "common_limitations": {"limitation"},
        "cross_study_research_gaps": {"research_gap"}
    }

    # Convert evidence records into normalized records.
    normalized_evidence = {}

    for evidence_id, evidence_item in evidence_lookup.items():

        normalized_evidence[evidence_id] = {
            **evidence_item,
            "_normalized_category": normalize_category(
                evidence_item.get("category")
            )
        }

    for field in COMPARISON_FIELDS:

        validated[field] = []

        items = comparison.get(field, [])

        if not isinstance(items, list):

            errors.append(
                f"{field} must be an array."
            )

            continue

        for index, item in enumerate(items):

            if not isinstance(item, dict):

                errors.append(
                    f"{field}[{index}] is not an object."
                )

                continue

            claim = item.get("claim")
            evidence_ids = item.get("evidence_ids", [])

            if (
                not isinstance(claim, str)
                or not claim.strip()
            ):

                errors.append(
                    f"{field}[{index}] has an empty claim."
                )

                continue

            if not isinstance(evidence_ids, list):

                errors.append(
                    f"{field}[{index}] has invalid evidence_ids."
                )

                continue

            # Keep only unique, known evidence IDs.
            valid_ids = list(dict.fromkeys(
                evidence_id
                for evidence_id in evidence_ids
                if (
                    isinstance(evidence_id, str)
                    and evidence_id in normalized_evidence
                )
            ))

            if not valid_ids:

                errors.append(
                    f"{field}[{index}] has no valid evidence."
                )

                continue

            accepted_categories = allowed_categories.get(
                field,
                set()
            )

            relevant_ids = []

            rejected_category_ids = []
            rejected_origin_ids = []


            for evidence_id in valid_ids:

                evidence_item = normalized_evidence[evidence_id]

                category = evidence_item["_normalized_category"]

                # Exclude unrelated evidence instead of rejecting
                # the entire claim.
                if category not in accepted_categories:

                    rejected_category_ids.append(evidence_id)
                    continue

                # Direct experimental comparisons must use
                # findings from each paper's own study.
                if field in current_study_only_fields:

                    origin = str(
                        evidence_item.get(
                            "evidence_origin",
                            "unclear"
                        )
                    ).strip().lower()

                    if origin != "current_study":

                        rejected_origin_ids.append(evidence_id)
                        continue

                relevant_ids.append(evidence_id)

            if rejected_category_ids:

                errors.append(
                    f"{field}[{index}] excluded evidence "
                    f"from unrelated categories: "
                    f"{rejected_category_ids}"
                )

            if rejected_origin_ids:

                errors.append(
                    f"{field}[{index}] excluded evidence "
                    "that does not establish findings from the "
                    f"paper's own study: {rejected_origin_ids}"
                )

            if not relevant_ids:

                errors.append(
                    f"{field}[{index}] has no evidence "
                    "that satisfies its category and origin rules."
                )

                continue


            # --------------------------------------------------
            # DETECT CLAIM INTENTS
            # --------------------------------------------------

            detected_intents = detect_claim_intents(
                claim.strip()
            )

            required_categories = set(
                mandatory_categories.get(field, set())
            )

            required_categories.update(
                detected_intents
            )

            # Map detected research concepts to the
            # categories used by the Analysis Agent.
            category_mapping = {
                "technical_approach": {
                    "technical_approach",
                    "methodology",
                    "supporting_approach"
                },

                "reported_result": {
                    "reported_result",
                    "main_finding"
                },

                "limitation": {
                    "limitation"
                },

                "research_gap": {
                    "research_gap"
                }
            }


            # --------------------------------------------------
            # CHECK EACH CLAIM CONCEPT AGAINST ITS EVIDENCE
            # --------------------------------------------------

            intent_errors = []

            current_study_comparison_fields = {
                "similarities",
                "differences"
            }

            current_study_comparison_categories = {
                "technical_approach",
                "reported_result"
            }

            for intent in required_categories:

                supported_categories = category_mapping.get(
                    intent,
                    {intent}
                )

                category_evidence_ids = [
                    evidence_id
                    for evidence_id in relevant_ids
                    if (
                        normalized_evidence[evidence_id][
                            "_normalized_category"
                        ] in supported_categories
                    )
                ]

                # Comparisons of selected papers' own methods and
                # results must use evidence from their current studies.
                if (
                    field in current_study_comparison_fields
                    and intent in current_study_comparison_categories
                ):

                    verified_current_study_ids = []

                    for evidence_id in category_evidence_ids:

                        origin = str(
                            normalized_evidence[evidence_id].get(
                                "evidence_origin",
                                "unclear"
                            )
                        ).strip().lower().replace("-", "_").replace(" ", "_")

                        if origin == "current_study":
                            verified_current_study_ids.append(evidence_id)

                    # Remove previous-study/background evidence from
                    # the final citations for these comparison concepts.
                    relevant_ids = [
                        evidence_id
                        for evidence_id in relevant_ids
                        if (
                            evidence_id not in category_evidence_ids
                            or evidence_id in verified_current_study_ids
                        )
                    ]

                    category_evidence_ids = verified_current_study_ids

                if not category_evidence_ids:

                    intent_errors.append(
                        f"Claim discusses '{intent}' but has "
                        "no supporting evidence from that category."
                    )

                    continue

                supporting_papers = {
                    int(
                        normalized_evidence[evidence_id]["paper_id"]
                    )
                    for evidence_id in category_evidence_ids
                }

                # Comparative claims need independent publication
                # support for each research concept.
                if (
                    field in MULTI_PAPER_FIELDS
                    and len(supporting_papers) < 2
                ):

                    intent_errors.append(
                        f"Claim discusses '{intent}', but "
                        f"only {len(supporting_papers)} "
                        "independent paper(s) support it."
                    )

            if intent_errors:

                for intent_error in intent_errors:

                    errors.append(
                        f"{field}[{index}]: {intent_error}"
                    )

                # Reject the entire compound claim.
                # Do not keep only its partially supported citations.
                continue

            # --------------------------------------------------
            # REQUIRE TWO DISTINCT PAPERS
            # --------------------------------------------------

            referenced_papers = {
                int(
                    normalized_evidence[evidence_id]["paper_id"]
                )
                for evidence_id in relevant_ids
            }

            if (
                field in MULTI_PAPER_FIELDS
                and len(referenced_papers) < 2
            ):

                errors.append(
                    f"{field}[{index}] requires relevant evidence "
                    "from at least two independent papers. "
                    f"Found {len(referenced_papers)}."
                )

                continue

            # --------------------------------------------------
            # BUILD VERIFIED CITATIONS
            # --------------------------------------------------

            citations = []

            for evidence_id in relevant_ids:

                evidence_item = normalized_evidence[evidence_id]

                citations.append({
                    "evidence_id": evidence_id,
                    "paper_id": evidence_item["paper_id"],
                    "paper_title": evidence_item["paper_title"],
                    "publication_year": evidence_item.get(
                        "publication_year"
                    ),
                    "page_number": evidence_item.get(
                        "page_number"
                    )
                })

            validated[field].append({
                "claim": claim.strip(),
                "evidence_ids": relevant_ids,
                "citations": citations
            })

    return validated, errors

def compare_research_papers(
    research_question: str,
    project_id: int,
    paper_ids: list[int] | None = None,
    max_papers: int = 5,
    max_chunks_per_paper: int = 5
) -> dict:
    """
    Compare multiple independent research publications.

    Each publication is analyzed separately before
    comparative synthesis.
    """

    if not research_question or not research_question.strip():
        raise ValueError(
            "Research question cannot be empty."
        )

    if not 1 <= max_papers <= 10:
        raise ValueError(
            "max_papers must be between 1 and 10."
        )

    if not 1 <= max_chunks_per_paper <= 30:
        raise ValueError(
            "max_chunks_per_paper must be between 1 and 30."
        )

    start_time = time.perf_counter()

    print("\n" + "=" * 65)
    print("COMPARATIVE RESEARCH SYNTHESIS AGENT")
    print("=" * 65)

    # --------------------------------------------------
    # STEP 1: LOAD PROJECT PAPERS
    # --------------------------------------------------

    print("\nLoading project publications...")

    db = SessionLocal()

    try:

        project_papers = get_project_papers_with_ids(
            db,
            project_id
        )

    finally:
        db.close()

    # Remove duplicate paper IDs.
    unique_papers = {}

    for paper in project_papers:

        paper_id = int(paper["paper_id"])

        unique_papers.setdefault(
            paper_id,
            paper
        )

    project_papers = list(unique_papers.values())

    # Optional paper selection.
    if paper_ids is not None:

        selected_ids = {
            int(paper_id)
            for paper_id in paper_ids
        }

        project_papers = [
            paper
            for paper in project_papers
            if int(paper["paper_id"]) in selected_ids
        ]

    project_papers = project_papers[:max_papers]

    if len(project_papers) < 2:

        return {
            "agent": "Comparative Synthesis Agent",
            "status": "insufficient_papers",
            "message": (
                "At least two distinct project publications "
                "are required for comparative synthesis."
            ),
            "papers_available": len(project_papers),
            "papers_compared": 0,
            "comparison": None
        }

    print(
        f"Found {len(project_papers)} distinct publications."
    )

    # --------------------------------------------------
    # STEP 2: ANALYZE EACH PAPER INDEPENDENTLY
    # --------------------------------------------------

    successful_papers = []
    all_evidence = []
    paper_analyses = []
    analysis_errors = []

    for paper in project_papers:

        paper_id = int(paper["paper_id"])

        print("\n" + "-" * 60)
        print(f"Analyzing PAPER {paper_id}")
        print(paper["title"])
        print("-" * 60)

        try:

            result = analyze_research(
                research_question=research_question,
                project_id=project_id,
                max_chunks=max_chunks_per_paper,
                paper_ids=[paper_id]
            )

        except Exception as error:

            analysis_errors.append({
                "paper_id": paper_id,
                "error": str(error)
            })

            print(
                f"Analysis failed for PAPER {paper_id}: {error}"
            )

            continue

        if result.get("status") != "completed":

            analysis_errors.append({
                "paper_id": paper_id,
                "status": result.get("status"),
                "message": result.get("message")
            })

            print(
                f"Skipping PAPER {paper_id}: "
                f"{result.get('status')}"
            )

            continue

        paper_evidence = extract_paper_evidence(
            paper,
            result
        )

        if not paper_evidence:

            analysis_errors.append({
                "paper_id": paper_id,
                "status": "no_verified_evidence",
                "message": (
                    "No citation-linked evidence was extracted."
                )
            })

            continue

        successful_papers.append(paper)

        all_evidence.extend(paper_evidence)

        paper_analyses.append({
            "paper_id": paper_id,
            "title": paper["title"],
            "publication_year": paper.get(
                "publication_year"
            ),
            "total_chunks_analyzed": result.get(
                "total_chunks_analyzed",
                0
            ),
            "verified_evidence_count": len(paper_evidence)
        })

        print(
            f"Verified evidence extracted: "
            f"{len(paper_evidence)}"
        )

    # --------------------------------------------------
    # STEP 3: REQUIRE TWO SUCCESSFUL PUBLICATIONS
    # --------------------------------------------------

    if len(successful_papers) < 2:

        return {
            "agent": "Comparative Synthesis Agent",
            "status": "insufficient_papers",
            "message": (
                "Fewer than two independent publications "
                "produced usable verified evidence. "
                "Comparative synthesis was stopped."
            ),
            "papers_compared": len(successful_papers),
            "paper_analyses": paper_analyses,
            "analysis_errors": analysis_errors,
            "sources": all_evidence,
            "comparison": None
        }

    print("\nIndependent paper analyses completed.")

    # --------------------------------------------------
    # STEP 4: PREPARE EVIDENCE LOOKUP
    # --------------------------------------------------

    evidence_lookup = {
        item["evidence_id"]: item
        for item in all_evidence
    }

    # --------------------------------------------------
    # STEP 4.5: SEMANTIC EVIDENCE CANDIDATE MATCHING
    # --------------------------------------------------

    print("\nIdentifying cross-publication evidence candidates...")

    try:

        evidence_matches = build_evidence_matches(
            evidence=all_evidence,
            top_k_per_paper_pair=3
        )

        print(
            f"Potential cross-publication evidence pairs: "
            f"{len(evidence_matches)}"
        )

    except Exception as error:

        print(
            f"Evidence matching unavailable: {error}"
        )

        # Matching is supplementary.
        # Original evidence remains available.
        evidence_matches = []

    # --------------------------------------------------
    # STEP 5: GENERATE COMPARATIVE SYNTHESIS
    # --------------------------------------------------

    print("\nGenerating comparative synthesis with Ollama...")


    system_prompt = """
You are a rigorous academic research comparison assistant.

You compare independent research publications using
verified evidence supplied in the user prompt.

Accuracy is more important than producing many claims.

You must:
- Compare the actual meaning of evidence statements.
- Verify that every citation supports its claim.
- Distinguish independent publications.
- Respect evidence categories and evidence origins.
- Avoid unsupported assumptions.
- Avoid inventing similarities, differences,
  results or research gaps.
- Return empty arrays when evidence is insufficient.
- Follow the supplied JSON schema exactly.

Never generate a claim merely to fill a category.
Never sacrifice evidence accuracy to produce
a more comprehensive-looking report.
"""


    user_prompt = build_comparison_prompt(
        research_question=research_question,
        papers=successful_papers,
        evidence=all_evidence,
        evidence_matches=evidence_matches
    )

    try:

        raw_response = ollama_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_format=COMPARISON_OUTPUT_SCHEMA
        )

        print("\nRAW OLLAMA COMPARATIVE RESPONSE:")
        print("=" * 70)
        print(raw_response)
        print("=" * 70)

        print(
            f"Comparison prompt length: {len(user_prompt)} characters"
        )

        parsed_comparison = parse_json_response(
            raw_response
        )

        if not isinstance(parsed_comparison, dict):
            raise ValueError(
                "Ollama returned an invalid comparison structure."
            )

        print_comparison_stage_diagnostics(
            "GENERATED",
            parsed_comparison,
            evidence_lookup
        )

    except Exception as error:

        return {
            "agent": "Comparative Synthesis Agent",
            "status": "generation_failed",
            "message": str(error),
            "papers_compared": len(successful_papers),
            "paper_analyses": paper_analyses,
            "sources": all_evidence,
            "analysis_errors": analysis_errors,
            "comparison": None
        }

    
    # --------------------------------------------------
    # STEP 5.5: SEMANTIC EVIDENCE VERIFICATION
    # --------------------------------------------------

    print("\nStarting independent semantic evidence verification...")

    try:

        if not isinstance(parsed_comparison, dict):

            raise ValueError(
                "Comparison generation did not return a valid JSON object."
            )

        verification_result = verify_comparison_evidence(
            comparison=parsed_comparison,
            evidence_lookup=evidence_lookup
        )

        if not verification_result.get("success"):

            raise ValueError(
                "Semantic evidence verification was unsuccessful."
            )

        parsed_comparison = verification_result["comparison"]

        print_comparison_stage_diagnostics(
            "AFTER SEMANTIC VERIFICATION",
            parsed_comparison,
            evidence_lookup
        )

        print("\nSemantic verification completed successfully.")

    except Exception as error:

        print(
            f"\nSemantic verification failed: {error}"
        )

        return {
            "agent": "Comparative Synthesis Agent",
            "status": "verification_failed",
            "message": (
                "Comparative results were not accepted because "
                "independent semantic evidence verification failed. "
                f"Details: {error}"
            ),
            "papers_compared": len(successful_papers),
            "paper_analyses": paper_analyses,
            "sources": all_evidence,
            "analysis_errors": analysis_errors,
            "comparison": None
        }


    # --------------------------------------------------
    # STEP 6: VALIDATE GENERATED CITATIONS
    # --------------------------------------------------

    print("\nValidating comparative evidence citations...")


    # The model must not generate its own evidence-quality rating.
    # These notes will be calculated from verified records below.
    parsed_comparison["evidence_quality_notes"] = []

    validated_comparison, validation_errors = (
        validate_comparison(
            parsed_comparison,
            evidence_lookup
        )
    )

    print_comparison_stage_diagnostics(
        "AFTER DETERMINISTIC VALIDATION",
        validated_comparison,
        evidence_lookup
    )

    # --------------------------------------------------
    # BUILD DETERMINISTIC EVIDENCE QUALITY NOTES
    # --------------------------------------------------

    unique_paper_ids = {
        int(item["paper_id"])
        for item in all_evidence
    }

    origin_counts = {
        "current_study": 0,
        "previous_study": 0,
        "unclear": 0
    }

    for item in all_evidence:

        origin = str(
            item.get("evidence_origin", "unclear")
        ).strip().lower()

        if origin not in origin_counts:
            origin = "unclear"

        origin_counts[origin] += 1

    quality_notes = [
        (
            f"Evidence was retrieved from "
            f"{len(unique_paper_ids)} distinct publications, "
            f"containing {len(all_evidence)} verified evidence records."
        ),
        (
            f"Evidence attribution: "
            f"{origin_counts['current_study']} current-study facts, "
            f"{origin_counts['previous_study']} previous-study facts, "
            f"and {origin_counts['unclear']} facts with unclear origin."
        )
    ]

    # Report uneven evidence coverage across publications.
    for paper in successful_papers:

        paper_id = int(paper["paper_id"])

        paper_records = [
            item
            for item in all_evidence
            if int(item["paper_id"]) == paper_id
        ]

        categories = {}

        for item in paper_records:

            category = str(
                item.get("category", "unknown")
            ).lower()

            categories[category] = (
                categories.get(category, 0) + 1
            )

        category_summary = ", ".join(
            f"{category}: {count}"
            for category, count in sorted(categories.items())
        )

        quality_notes.append(
            f"Paper {paper_id} has {len(paper_records)} "
            f"evidence records. Category coverage: "
            f"{category_summary or 'No classified categories'}."
        )

    # Keep the existing output structure.
    validated_comparison["evidence_quality_notes"] = [
        {
            "claim": note,
            "evidence_ids": [],
            "citations": []
        }
        for note in quality_notes
    ]


    valid_claim_count = sum(
        len(validated_comparison[field])
        for field in COMPARISON_FIELDS
    )

    if valid_claim_count == 0:

        return {
            "agent": "Comparative Synthesis Agent",
            "status": "invalid_response",
            "message": (
                "No valid evidence-backed comparative claims "
                "were returned by the synthesis model."
            ),
            "validation_errors": validation_errors,
            "papers_compared": len(successful_papers),
            "paper_analyses": paper_analyses,
            "sources": all_evidence,
            "comparison": None
        }

    # --------------------------------------------------
    # STEP 7: PERFORMANCE REPORT
    # --------------------------------------------------

    execution_time = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("COMPARATIVE SYNTHESIS COMPLETED")
    print("=" * 65)

    print(
        f"Independent papers compared: "
        f"{len(successful_papers)}"
    )

    print(
        f"Verified evidence records: "
        f"{len(all_evidence)}"
    )

    print(
        f"Valid comparative claims: "
        f"{valid_claim_count}"
    )

    print(
        f"Execution time: {execution_time:.2f} seconds"
    )

    print("=" * 65)

    # --------------------------------------------------
    # STEP 8: RETURN COMPARATIVE REPORT
    # --------------------------------------------------

    return {
        "agent": "Comparative Synthesis Agent",
        "status": "completed",
        "research_question": research_question,
        "project_id": project_id,
        "papers_compared": len(successful_papers),
        "paper_analyses": paper_analyses,
        "comparison": validated_comparison,
        "sources": all_evidence,
        "analysis_errors": analysis_errors,
        "validation_errors": validation_errors,
        "total_evidence_records": len(all_evidence),
        "total_comparative_claims": valid_claim_count,
        "execution_time_seconds": round(
            execution_time,
            2
        )
    }



