import re
import json
import time

from app.vectorstore.semantic_search import (
    search_relevant_chunks
)

from app.integrations.ollama_client import (
    ollama_client
)


# Fields that require structured evidence citations.
CITATION_FIELDS = [
    "main_findings",
    "methodologies",
    "technical_approaches",
    "supporting_approaches",
    "reported_results",
    "limitations",
    "research_gaps"
]

ANALYSIS_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "main_findings": {
            "type": "array",
            "items": {"type": "string"}
        },
        "methodologies": {
            "type": "array",
            "items": {"type": "string"}
        },
        "technical_approaches": {
            "type": "array",
            "items": {"type": "string"}
        },
        "supporting_approaches": {
            "type": "array",
            "items": {"type": "string"}
        },
        "reported_results": {
            "type": "array",
            "items": {"type": "string"}
        },
        "limitations": {
            "type": "array",
            "items": {"type": "string"}
        },
        "research_gaps": {
            "type": "array",
            "items": {"type": "string"}
        },
        "relevance_to_question": {
            "type": "string"
        },
        "overall_summary": {
            "type": "string"
        },
        "evidence_quality_notes": {
            "type": "array",
            "items": {"type": "string"}
        }
    },
    "required": [
        "main_findings",
        "methodologies",
        "technical_approaches",
        "reported_results",
        "limitations",
        "research_gaps",
        "relevance_to_question",
        "overall_summary",
        "evidence_quality_notes"
    ]
}

EVIDENCE_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "methodology",
                            "technical_approach",
                            "supporting_approach",
                            "application",
                            "reported_result",
                            "limitation",
                            "research_gap"
]
                    },
                    "claim": {
                        "type": "string",
                        "maxLength": 400
                    },
                    "evidence_quote": {
                        "type": "string",
                        "maxLength": 400
                    }
                },
                "required": [
                    "category",
                    "claim",
                    "evidence_quote"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["facts"],
    "additionalProperties": False
}

# Generic placeholder claims that must never be accepted.
PLACEHOLDER_PHRASES = [
    "a research finding supported by the evidence",
    "a methodology used in the research",
    "a technical approach described in the evidence",
    "a reported result with accurate numerical values",
    "a research limitation supported by evidence",
    "a research gap supported by the evidence",
    "a research gap supported by evidence"
]


def parse_json_response(response: str) -> dict:
    """Extract and parse a JSON object from an LLM response."""

    response_text = response.strip()

    json_start = response_text.find("{")
    json_end = response_text.rfind("}")

    if json_start == -1 or json_end == -1:
        raise ValueError("No JSON object found.")

    return json.loads(
        response_text[json_start:json_end + 1]
    )



def validate_structured_analysis(
    analysis: dict,
    extracted_facts: list
) -> list:
    """Validate selected FACT_ID values and their categories."""

    errors = []

    if not isinstance(analysis, dict):
        return ["Analysis must be a JSON object."]

    fact_lookup = {
        fact["fact_id"]: fact
        for fact in extracted_facts
        if isinstance(fact, dict) and "fact_id" in fact
    }

    expected_categories = {
        "methodologies": "methodology",
        "technical_approaches": "technical_approach",
        "supporting_approaches": "supporting_approach",
        "reported_results": "reported_result",
        "limitations": "limitation",
        "research_gaps": "research_gap"
    }

    total_claims = 0

    for field in CITATION_FIELDS:

        items = analysis.get(field)

        if not isinstance(items, list):
            errors.append(f"{field} must be a list.")
            continue

        field_fact_ids = set()

        for index, fact_id in enumerate(items):

            if not isinstance(fact_id, str) or not fact_id.strip():
                errors.append(
                    f"{field}[{index}] must be a non-empty FACT_ID string."
                )
                continue

            total_claims += 1

            if fact_id not in fact_lookup:
                errors.append(
                    f"{field}[{index}] references unknown FACT_ID: "
                    f"{fact_id}"
                )
                continue

            if fact_id in field_fact_ids:
                errors.append(
                    f"{field}[{index}] duplicates FACT_ID within "
                    f"{field}: {fact_id}"
                )
                continue

            field_fact_ids.add(fact_id)

            # Main findings can contain facts from any category.
            if field == "main_findings":
                continue

            expected_category = expected_categories.get(field)

            actual_category = fact_lookup[fact_id].get("category")

            if actual_category != expected_category:
                errors.append(
                    f"{field}[{index}] uses {fact_id} with category "
                    f"'{actual_category}', but expected "
                    f"'{expected_category}'."
                )

    if total_claims == 0:
        errors.append(
            "Analysis contains no selected research facts."
        )

    for field in ["relevance_to_question", "overall_summary"]:

        value = analysis.get(field)

        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"{field} must be a non-empty string."
            )

    notes = analysis.get("evidence_quality_notes")

    if not isinstance(notes, list):
        errors.append(
            "evidence_quality_notes must be a list."
        )
    else:
        for index, note in enumerate(notes):

            if not isinstance(note, str) or not note.strip():
                errors.append(
                    f"evidence_quality_notes[{index}] "
                    "must be a non-empty string."
                )

    return errors


def normalize_analysis_categories(
    analysis: dict,
    facts: list[dict]
) -> dict:
    """
    Rebuild category arrays using verified Python evidence.
    """

    # Create a lookup of FACT_ID -> actual evidence category.
    fact_lookup = {
        fact["fact_id"]: fact["category"]
        for fact in facts
        if isinstance(fact, dict) and "fact_id" in fact
    }

    # Define the correct category mapping.
    category_mapping = {
        "methodologies": "methodology",
        "technical_approaches": "technical_approach",
        "supporting_approaches": "supporting_approach",
        "reported_results": "reported_result",
        "limitations": "limitation",
        "research_gaps": "research_gap"
    }

    # Build main findings deterministically from verified evidence.
    #
    # Main findings should represent the primary research content:
    # - Research methodologies
    # - Direct technical approaches
    # - Real-world applications
    # - Reported experimental results
    #
    # Limitations, research gaps and supporting approaches remain
    # in their dedicated categories.

    main_finding_categories = {
        "methodology",
        "technical_approach",
        "application",
        "reported_result"
    }

    analysis["main_findings"] = list(dict.fromkeys(
        fact["fact_id"]
        for fact in facts
        if isinstance(fact, dict)
        and isinstance(fact.get("fact_id"), str)
        and fact.get("category") in main_finding_categories
    ))

    # Rebuild category arrays using verified Python categories.
    for field, expected_category in category_mapping.items():

        valid_ids = [
            fact_id
            for fact_id, actual_category in fact_lookup.items()
            if actual_category == expected_category
        ]

        analysis[field] = valid_ids

    return analysis

def format_analysis_citations(
    analysis: dict,
    extracted_facts: list
) -> dict:
    """
    Convert selected FACT_ID values into verified claims
    with Python-generated source citations.
    """

    formatted_analysis = analysis.copy()

    # Create a FACT_ID lookup.
    fact_lookup = {
        fact["fact_id"]: fact
        for fact in extracted_facts
        if isinstance(fact, dict) and "fact_id" in fact
    }

    for field in CITATION_FIELDS:

        formatted_items = []

        for fact_id in analysis[field]:

            fact = fact_lookup[fact_id]

            claim = fact["claim"].strip()
            source_number = fact["source_number"]

            formatted_items.append(
                f"{claim} [SOURCE {source_number}]"
            )

        formatted_analysis[field] = formatted_items

    return formatted_analysis


def classify_evidence_sentence(sentence: str):

    text = sentence.lower()

    # Research gaps
    research_gap_keywords = [
        "limited number of studies",
        "limited attention",
        "no comprehensive survey",
        "no comprehensive assessment",
        "lack of research",
        "lack of comprehensive research",
        "limited research",
        "few studies",
        "unanswered research"
    ]

    if any(keyword in text for keyword in research_gap_keywords):
        return "research_gap"

    # Supporting approaches.
    # These improve general model performance but are not
    # necessarily demonstrated as workplace safety techniques.
    supporting_approach_keywords = [
        "tensor-train deep compression",
        "ttdc"
    ]

    if any(keyword in text for keyword in supporting_approach_keywords):
        return "supporting_approach"

    # Technical approaches directly relevant to detection.
    technical_keywords = [
        "yolo",
        "fast-rcnn",
        "fast r-cnn",
        "object detection approach",
        "deep learning-based object detection",
        "convolutional neural network",
        "cnn architecture"
    ]

    if any(keyword in text for keyword in technical_keywords):
        return "technical_approach"

    # Reported results
    result_keywords = [
        "average precision",
        "average recall",
        "precision rate",
        "recall rate",
        "accuracy rate",
        "f1-score",
        "f1 score"
    ]

    if any(keyword in text for keyword in result_keywords):
        return "reported_result"

    # Limitations
    limitation_keywords = [
        "insufficient availability",
        "insufficient training samples",
        "overfitting",
        "data privacy",
        "data security",
        "substantial challenge",
        "time-consuming",
        "expensive",
        "labelling errors",
        "labeling errors",
        "noise in",
        "data inconsistency",
        "data silos",
        "insufficient data",
        "high-quality data",
        "data quality",
        "data annotation",
        "data privacy",
        "privacy and security",
        "data security",
        "manually annotating",
        "manual annotation",
        "time-consuming",
        "expensive",
        "annotation cost"
    ]

    if any(keyword in text for keyword in limitation_keywords):
        return "limitation"

    # Workplace safety applications
    application_keywords = [
        "hazardous zone",
        "safety helmet",
        "non-hardhat",
        "safety monitoring",
        "workplace surveillance"
    ]

    if any(keyword in text for keyword in application_keywords):
        return "application"

    return None

def extract_candidate_sentences(source_text: str):

    # Remove repeated PDF page headers and footers.
    cleaned_text = re.sub(
        r"Volume\s+\d+.*?All rights reserved\s+\d+",
        "",
        source_text,
        flags=re.IGNORECASE
    )

    # Remove figure captions and everything following them.
    cleaned_text = re.sub(
        r"Figure\s+\d+\s*:.*",
        "",
        cleaned_text,
        flags=re.IGNORECASE
    )

    # Remove section headings that sometimes become attached
    # to the beginning of extracted sentences.
    headings = [
        "Object Detection",
        "Data Privacy and Security",
        "Data Labelling",
        "Data Labeling",
        "Data Quality and Quantity",
        "Complexity"
    ]

    for heading in headings:
        cleaned_text = re.sub(
            rf"(?im)^\s*{re.escape(heading)}\s*$",
            "",
            cleaned_text
        )

    # Split into sentences.
    sentences = re.split(
        r'(?<=[.!?])\s+(?=[A-Z(])',
        cleaned_text
    )

    candidates = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        # Remove section headings accidentally attached
        # to the beginning of extracted sentences.
        for heading in headings:
            sentence = re.sub(
                rf"(?i)^\s*{re.escape(heading)}\s+",
                "",
                sentence
            ).strip()

        # Reject incomplete sentences caused by PDF extraction
        # or figure captions interrupting the original text.
        if not re.search(r'[.!?]["\')\]]*$', sentence):
            continue

        # Reject fragments that begin in the middle of a sentence.
        # Allow opening brackets and quotation marks.
        if not re.match(r'^[\s"\(\[]*[A-Z]', sentence):
            continue

        # Avoid very short fragments and long contaminated passages.
        if len(sentence) < 45 or len(sentence) > 400:
            continue

        # Reject document titles and generic author commentary.
        excluded_phrases = [
            "application of automated intelligent",
            "acknowledgment",
            "however, we have discussed the employment of deep learning",
            "however, it is noteworthy that safety management"
        ]

        sentence_lower = sentence.lower()

        if any(
            phrase in sentence_lower
            for phrase in excluded_phrases
        ):
            continue

        category = classify_evidence_sentence(sentence)

        if category is None:
            continue

        candidates.append({
            "category": category,
            "claim": sentence,
            "evidence_quote": sentence
        })

    return candidates

def extract_evidence_facts(evidence: list[dict]) -> list[dict]:

    extracted_facts = []

    for item in evidence:

        source_number = item["source_number"]
        source_text = item["text"]

        print(
            f"Extracting facts from SOURCE {source_number}..."
        )

        # Step 1: Extract candidate sentences using Python.

        candidates = extract_candidate_sentences(source_text)

        # Step 2: Verify every candidate against original text.

        for fact in candidates:

            category = fact["category"]
            claim = fact["claim"]
            evidence_quote = fact["evidence_quote"]

            normalized_quote = " ".join(
                evidence_quote.lower().split()
            )

            normalized_source = " ".join(
                source_text.lower().split()
            )

            if normalized_quote not in normalized_source:
                continue

            # Step 3: Reject duplicate evidence.

            duplicate_exists = any(
                existing["source_number"] == source_number
                and " ".join(
                    existing["evidence_quote"].lower().split()
                ) == normalized_quote
                for existing in extracted_facts
            )

            if duplicate_exists:
                continue

            # Step 4: Save verified evidence.

            extracted_facts.append({
                "category": category,
                "claim": claim,
                "evidence_quote": evidence_quote,
                "source_number": source_number
            })

    print(
        f"Evidence extraction completed: "
        f"{len(extracted_facts)} facts extracted."
    )

    return extracted_facts

def analyze_research(
    research_question: str,
    project_id: int,
    max_chunks: int = 10,
    paper_ids: list[int] = None
) -> dict:

    if not research_question or not research_question.strip():
        raise ValueError("Research question cannot be empty.")

    if not 1 <= max_chunks <= 30:
        raise ValueError("max_chunks must be between 1 and 30.")

    print("\nStarting Research Analysis Agent...")

    # Performance monitoring
    total_start_time = time.perf_counter()

    stage_timings = {}

    def record_stage(stage_name, start_time):
        stage_timings[stage_name] = (
            time.perf_counter() - start_time
        )

    # Step 1: Retrieve relevant research chunks.
    retrieval_start = time.perf_counter()

    search_result = search_relevant_chunks(
        query=research_question,
        project_id=project_id,
        limit=max_chunks,
        score_threshold=0.30,
        paper_ids=paper_ids
    )

    record_stage(
        "Semantic retrieval (including embedding work)",
        retrieval_start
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

    # Step 2.5: Extract individual facts from each source.

    print("\nStarting Evidence Extraction...")

    extraction_start = time.perf_counter()

    extracted_facts = extract_evidence_facts(evidence)

    record_stage(
        "Evidence extraction",
        extraction_start
    )

    fact_id_start = time.perf_counter()

    extracted_facts_text = ""

    for index, fact in enumerate(extracted_facts, start=1):

        fact_id = f"FACT_{index:03d}"

        # Store the ID for later citation mapping.
        fact["fact_id"] = fact_id

        extracted_facts_text += (
            f"FACT_ID: {fact_id}\n"
            f"CATEGORY: {fact['category'].upper()}\n"
            f"CLAIM: {fact['claim']}\n"
            f"EVIDENCE QUOTE: {fact['evidence_quote']}\n\n"
        )

    print(f"Assigned IDs to {len(extracted_facts)} verified facts.")
    record_stage(
        "Fact ID assignment",
        fact_id_start
    )

    # Stop analysis if no verified facts were extracted.
    if not extracted_facts:
        return {
            "agent": "Analysis Agent",
            "status": "no_verified_facts",
            "message": (
                "No verified research facts could be extracted "
                "from the retrieved evidence. Analysis was stopped "
                "to prevent unsupported findings."
            ),
            "analysis": None,
            "sources": evidence
        }

    print("\nEXTRACTED RESEARCH FACTS:")
    print("=" * 60)
    print(extracted_facts_text)
    print("=" * 60)


    # Step 3: Build the initial analysis structure using Python.
    # No Ollama generation is required because the verified facts
    # already contain the information needed for categorization.

    print("\nBuilding structured analysis using verified evidence...")

    validation_start = time.perf_counter()

    analysis = {
        "main_findings": [],
        "methodologies": [],
        "technical_approaches": [],
        "supporting_approaches": [],
        "reported_results": [],
        "limitations": [],
        "research_gaps": [],
        "relevance_to_question": "Pending deterministic synthesis.",
        "overall_summary": "Pending deterministic synthesis.",
        "evidence_quality_notes": []
    }

    # Step 4: Normalize all categories using verified Python evidence.

    analysis = normalize_analysis_categories(
        analysis,
        extracted_facts
    )

    # Step 5: Validate the normalized evidence structure.

    validation_errors = validate_structured_analysis(
        analysis,
        extracted_facts
    )

    if validation_errors:

        print("\nFACT_ID validation failed.")

        return {
            "agent": "Analysis Agent",
            "status": "fact_validation_failed",
            "message": (
                "Analysis rejected because evidence validation "
                "failed."
            ),
            "validation_errors": validation_errors,
            "analysis": analysis,
            "sources": evidence
        }

    print("\nFACT_ID validation successful.")
    print("All category assignments are based on verified evidence.")

    record_stage(
        "Normalization and validation",
        validation_start
    )

    # Step 8: Generate topic-independent academic summaries.
    # Uses verified facts directly, avoiding a second Ollama request.

    print("\nGenerating Academic Synthesis...")

    synthesis_start = time.perf_counter()

    # --------------------------------------------------
    # 1. Build a lookup of verified facts
    # --------------------------------------------------

    fact_lookup = {
        fact["fact_id"]: fact
        for fact in extracted_facts
        if isinstance(fact, dict) and "fact_id" in fact
    }


    def get_fact_sentence(fact_id):
        """Return a verified claim with its source citation."""

        fact = fact_lookup.get(fact_id)

        if not fact:
            return ""

        claim = fact.get("claim", "").strip()
        source_number = fact.get("source_number", "?")

        if not claim:
            return ""

        return f"{claim} [SOURCE {source_number}]"


    def get_facts_by_category(categories):
        """Retrieve verified facts belonging to selected categories."""

        if isinstance(categories, str):
            categories = [categories]

        return [
            fact
            for fact in extracted_facts
            if fact.get("category", "").upper() in categories
        ]


    def build_fact_paragraph(facts):
        """Build a paragraph from verified claims without duplication."""

        sentences = []
        used_ids = set()

        for fact in facts:
            fact_id = fact.get("fact_id")

            if not fact_id or fact_id in used_ids:
                continue

            sentence = get_fact_sentence(fact_id)

            if sentence:
                sentences.append(sentence)
                used_ids.add(fact_id)

        return " ".join(sentences)


    # --------------------------------------------------
    # 2. Retrieve facts by their general categories
    # --------------------------------------------------

    methodology_facts = get_facts_by_category("METHODOLOGY")

    technical_facts = get_facts_by_category("TECHNICAL_APPROACH")

    application_facts = get_facts_by_category("APPLICATION")

    result_facts = get_facts_by_category("REPORTED_RESULT")

    supporting_facts = get_facts_by_category("SUPPORTING_APPROACH")

    limitation_facts = get_facts_by_category("LIMITATION")

    gap_facts = get_facts_by_category("RESEARCH_GAP")

    finding_facts = get_facts_by_category("MAIN_FINDING")


    # --------------------------------------------------
    # 3. Generate relevance to the research question
    # --------------------------------------------------

    relevance_sections = []

    relevance_sections.append(
        f"The retrieved evidence addresses the research question: "
        f"'{research_question}'"
    )

    primary_facts = (
        methodology_facts
        + technical_facts
        + application_facts
        + finding_facts
    )

    primary_paragraph = build_fact_paragraph(primary_facts)

    if primary_paragraph:
        relevance_sections.append(
            "The evidence describes the following research methods, "
            "technical approaches and applications: "
            + primary_paragraph
        )

    if result_facts:
        relevance_sections.append(
            "The reported outcomes provide further evidence about "
            "the performance or findings of the investigated approaches: "
            + build_fact_paragraph(result_facts)
        )

    if limitation_facts:
        relevance_sections.append(
            "The evidence also identifies limitations that affect "
            "the investigated approaches: "
            + build_fact_paragraph(limitation_facts)
        )

    if supporting_facts:
        relevance_sections.append(
            "Additional supporting approaches are discussed in the evidence: "
            + build_fact_paragraph(supporting_facts)
        )

    if gap_facts:
        relevance_sections.append(
            "The identified research gaps indicate areas where "
            "further investigation may be required: "
            + build_fact_paragraph(gap_facts)
        )

    deterministic_relevance = "\n\n".join(relevance_sections)


    # --------------------------------------------------
    # 4. Generate the overall academic summary
    # --------------------------------------------------

    summary_paragraphs = []

    # Paragraph 1: Research methods, approaches and applications.

    approach_facts = (
        methodology_facts
        + technical_facts
        + application_facts
        + finding_facts
    )

    approach_paragraph = build_fact_paragraph(approach_facts)

    if approach_paragraph:
        summary_paragraphs.append(
            "Research Approaches and Applications\n"
            + approach_paragraph
        )

    # Paragraph 2: Reported results.

    if result_facts:
        summary_paragraphs.append(
            "Reported Results\n"
            + build_fact_paragraph(result_facts)
        )

    # Paragraph 3: Supporting approaches.

    if supporting_facts:
        summary_paragraphs.append(
            "Supporting Approaches\n"
            + build_fact_paragraph(supporting_facts)
        )

    # Paragraph 4: Limitations.

    if limitation_facts:
        summary_paragraphs.append(
            "Limitations\n"
            + build_fact_paragraph(limitation_facts)
        )

    # Paragraph 5: Research gaps.

    if gap_facts:
        summary_paragraphs.append(
            "Research Gaps\n"
            + build_fact_paragraph(gap_facts)
        )

    deterministic_summary = "\n\n".join(summary_paragraphs)


    # --------------------------------------------------
    # 5. Generate evidence quality notes
    # --------------------------------------------------

    evidence_quality_notes = []

    distinct_papers = {
        item.get("paper_id")
        for item in evidence
        if item.get("paper_id") is not None
    }

    if len(distinct_papers) == 1:
        evidence_quality_notes.append(
            "The retrieved evidence comes from a single research paper. "
            "Although multiple passages were retrieved, they do not "
            "represent independent research publications."
        )

    elif len(distinct_papers) > 1:
        evidence_quality_notes.append(
            f"The retrieved evidence includes {len(distinct_papers)} "
            "distinct research papers."
        )

    if not methodology_facts:
        evidence_quality_notes.append(
            "The retrieved facts do not contain explicitly classified "
            "methodological descriptions."
        )

    if not result_facts:
        evidence_quality_notes.append(
            "No explicitly classified reported results were identified "
            "in the extracted evidence."
        )

    if not limitation_facts:
        evidence_quality_notes.append(
            "No explicitly classified research limitations were identified."
        )

    if not gap_facts:
        evidence_quality_notes.append(
            "No explicitly classified research gaps were identified."
        )

    if not evidence_quality_notes:
        evidence_quality_notes.append(
            "Evidence quality should be assessed using the source coverage, "
            "methodological detail and reported findings of the retrieved papers."
        )


    # --------------------------------------------------
    # 6. Save the generated synthesis
    # --------------------------------------------------

    analysis["relevance_to_question"] = deterministic_relevance

    analysis["overall_summary"] = deterministic_summary

    analysis["evidence_quality_notes"] = evidence_quality_notes


    print("\nACADEMIC SYNTHESIS GENERATED")
    print("-" * 60)

    print("\nRELEVANCE TO QUESTION:")
    print(analysis["relevance_to_question"])

    print("\nOVERALL SUMMARY:")
    print(analysis["overall_summary"])

    print("\nEVIDENCE QUALITY NOTES:")
    print(analysis["evidence_quality_notes"])

    print("\nAcademic synthesis completed without an additional LLM call.")

    record_stage(
        "Deterministic academic synthesis",
        synthesis_start
    )

    # Step 9: Convert FACT_ID values into claims and citations using Python.
    citation_start = time.perf_counter()

    formatted_analysis = format_analysis_citations(
        analysis,
        extracted_facts
    )

    record_stage(
        "Citation formatting",
        citation_start
    )

    # --------------------------------------------------
    # PERFORMANCE REPORT
    # --------------------------------------------------

    total_execution_time = (
        time.perf_counter() - total_start_time
    )

    print("\n" + "=" * 60)
    print("ANALYSIS AGENT PERFORMANCE REPORT")
    print("=" * 60)

    for stage_name, duration in stage_timings.items():

        percentage = (
            duration / total_execution_time
        ) * 100

        print(
            f"{stage_name:<45} "
            f"{duration:>8.2f} sec "
            f"({percentage:>5.1f}%)"
        )

    print("-" * 60)

    print(
        f"{'TOTAL EXECUTION TIME':<45} "
        f"{total_execution_time:>8.2f} sec"
    )

    print(
        f"{'TOTAL IN MINUTES':<45} "
        f"{total_execution_time / 60:>8.2f} min"
    )

    print("=" * 60)

    # Step 10: Return structured analysis.
    return {
        "agent": "Analysis Agent",
        "status": "completed",
        "research_question": research_question,
        "total_chunks_analyzed": len(chunks),
        "analysis": formatted_analysis,
        "sources": evidence
    }
