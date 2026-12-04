import re
import json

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

    # Keep valid FACT_ID values in main findings.
    # Supporting approaches remain in their own category
    # rather than being presented as primary safety findings.
    main_findings = analysis.get("main_findings", [])

    if not isinstance(main_findings, list):
        main_findings = []

    analysis["main_findings"] = list(dict.fromkeys(
        fact_id
        for fact_id in main_findings
        if isinstance(fact_id, str)
        and fact_id in fact_lookup
        and fact_lookup[fact_id] != "supporting_approach"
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
        "data annotation"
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
            rf"(?i)\b{re.escape(heading)}\b",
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
            "especially for specialized domains, can be costly due to the need for domain experts",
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

    # Step 1: Retrieve relevant research chunks.
    search_result = search_relevant_chunks(
        query=research_question,
        project_id=project_id,
        limit=max_chunks,
        score_threshold=0.30,
        paper_ids=paper_ids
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

    extracted_facts = extract_evidence_facts(evidence)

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

    # Step 3: Define the structured output format.
    # These are empty lists intentionally.
    # Ollama must generate actual claims from the evidence.


    # Step 4: Construct the analysis prompt.


    system_prompt = """
You are an academic research analysis assistant.

Your task is to organize VERIFIED RESEARCH FACTS
to answer the supplied research question.

IMPORTANT:
Every research fact has a unique FACT_ID.
These facts have already been checked against their
original research source quotations.

You must use ONLY the supplied facts.

STRICT RULES:

1. Never invent facts, algorithms, statistics or findings.
2. Never create or modify FACT_ID values.
3. Never generate source numbers.
4. Never refer to a fact that does not exist in the supplied facts.
5. Do not introduce information from general knowledge.
6. Do not create research gaps unless explicitly supported.
7. Do not confuse general AI applications with workplace safety.
8. Do not repeat the same finding in multiple categories.
9. Keep claims concise and academically appropriate.

CATEGORY CLASSIFICATION:

main_findings:
Important findings directly relevant to the research question.

methodologies:
Research methods, study designs and experimental procedures.

technical_approaches:
Specific algorithms and models directly used in workplace
safety monitoring, such as object detection and PPE detection.

supporting_approaches:
Supporting techniques that improve general model performance,
feature learning, compression, processing speed or efficiency,
but are not directly demonstrated as workplace safety
detection techniques in the supplied evidence.

reported_results:
Actual experimental outcomes and numerical measurements.

limitations:
Technical, practical and methodological limitations.

research_gaps:
Research gaps explicitly identified or clearly supported
by the supplied facts.

FACT SELECTION:

- Select only relevant FACT_ID values.
- A fact may be excluded if it is not relevant.
- Do not duplicate FACT_ID values unnecessarily.
- Do not place proposed solutions under reported_results.
- Do not classify PPE itself as a deep learning technique.
- Detecting PPE is a computer vision application.
- Keep supporting approaches separate from directly
  demonstrated workplace safety techniques.
- Do not classify TTDC or similar general optimization
  techniques as direct safety detection approaches.

SUMMARY:

For relevance_to_question:
Explain the relationship between the research question
and the selected FACT_IDs.

For overall_summary:
Summarize ONLY information directly supported by
the supplied verified research facts.

For evidence_quality_notes:
Mention limitations of the available evidence.

STRICT SUMMARY RULES:

1. Do not introduce facts that are absent from the supplied facts.
2. Do not introduce new algorithms, statistics or findings.
3. Do not make claims about studies that were not supplied.
4. Do not claim that a technique is effective unless
   the supplied facts contain supporting results.
5. Distinguish reported experimental results from
   proposed approaches.
6. Mention limited source coverage when applicable.
7. Keep summaries concise and evidence-based.

OUTPUT FORMAT:

Return JSON with these fields:

{
    "main_findings": ["FACT_1"],
    "methodologies": ["FACT_2"],
    "technical_approaches": ["FACT_3"],
    "reported_results": ["FACT_4"],
    "limitations": ["FACT_5"],
    "research_gaps": ["FACT_6"],
    "supporting_approaches": ["FACT_7"],
    "relevance_to_question": "Explanation",
    "overall_summary": "Summary",
    "evidence_quality_notes": ["Evidence quality note"]
}

The FACT_ID strings above are examples only.
Use actual FACT_ID values from the supplied evidence.

If a category has no relevant facts, return an empty list.

Return ONLY valid JSON.
Do not use Markdown or additional explanations.
"""



    user_prompt = f"""
RESEARCH QUESTION:
{research_question}

VERIFIED RESEARCH FACTS:
{extracted_facts_text}

TASK:

Analyze the verified research facts and organize them
into the six research categories.

Use ONLY the FACT_ID values provided above.

Return FACT_ID values instead of writing new claims.

CATEGORY GUIDANCE:

1. main_findings:
   Select important findings directly related to the question.

2. methodologies:
   Select research methods and experimental procedures.

3. technical_approaches:
   Select algorithms, models and technical implementations.

4. reported_results:
   Select actual numerical results and measured outcomes.

5. limitations:
   Select documented technical and practical limitations.

6. research_gaps:
   Select explicitly supported research gaps.

7. supporting_approaches:
   Select supporting techniques that improve general model
   performance but are not directly demonstrated as
   workplace safety detection techniques.

IMPORTANT:

- Do not invent FACT_ID values.
- Do not invent source numbers.
- Do not create new research facts.
- Do not repeat the same FACT_ID unnecessarily.
- Do not classify general AI applications as workplace
  safety research gaps.
- A proposed solution is not an experimental result.

For relevance_to_question:
Explain how the selected facts answer the research question.

For overall_summary:
Summarize the important findings.

For evidence_quality_notes:
Explain the limitations of the available evidence.

Return the exact JSON structure defined by the output schema.

Return ONLY valid JSON.
"""

    # Step 5: Generate structured analysis using verified FACT_IDs.
    response = ollama_client.generate(
        system_prompt,
        user_prompt,
        output_format=ANALYSIS_OUTPUT_SCHEMA
    )

    print("\n" + "=" * 60)
    print("RAW ANALYSIS MODEL RESPONSE")
    print("=" * 60)
    print(response)
    print("=" * 60 + "\n")

    try:
        analysis = parse_json_response(response)

    except (json.JSONDecodeError, ValueError) as error:
        return {
            "agent": "Analysis Agent",
            "status": "invalid_response",
            "message": f"Ollama returned invalid JSON: {error}",
            "raw_response": response,
            "sources": evidence
        }

    # Normalize categories using verified Python evidence.
    analysis = normalize_analysis_categories(
        analysis,
        extracted_facts
)

    # Step 6: Validate selected FACT_ID values.
    validation_errors = validate_structured_analysis(
        analysis,
        extracted_facts
    )

    # Step 7: Attempt one repair if validation fails.
    if validation_errors:

        print("FACT_ID validation failed.")
        print("Attempting one analysis repair...")


        repair_system_prompt = system_prompt + """

REPAIR MODE:

The previous analysis failed FACT_ID category validation.

You MUST correct every validation error before returning the analysis.

STRICT FACT CATEGORY RULES:

1. main_findings:
   - May contain FACT_ID values from any category.

2. methodologies:
   - May ONLY contain facts with category "methodology".

3. technical_approaches:
   - May ONLY contain facts with category "technical_approach".

4. reported_results:
   - May ONLY contain facts with category "reported_result".

5. limitations:
   - May ONLY contain facts with category "limitation".

6. research_gaps:
   - May ONLY contain facts with category "research_gap".

7. supporting_approaches:
   - May ONLY contain facts with category "supporting_approach".

IMPORTANT:
- Check the category of every FACT_ID before selecting it.
- Never place a FACT_ID in a category that does not match its actual category.
- If a fact does not match a category, remove it from that category.
- Do not invent FACT_ID values.
- Do not duplicate a FACT_ID within the same category.
- A FACT_ID may appear in main_findings and another appropriate category.
- Return an empty list if no suitable facts exist.
- Preserve only claims supported by the verified facts.
- Do not create claims or source numbers.
- Follow the original JSON output schema exactly.
- Return only valid JSON.
- Keep supporting approaches separate from direct
  workplace safety detection techniques.
"""

        repair_user_prompt = f"""
RESEARCH QUESTION:
{research_question}

VERIFIED RESEARCH FACTS:
{extracted_facts_text}

PREVIOUS ANALYSIS:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

VALIDATION ERRORS:
{json.dumps(validation_errors, ensure_ascii=False, indent=2)}

YOUR TASK:

Repair the previous analysis using the verified facts.

Before selecting each FACT_ID, check its actual category.

Use this exact category mapping:

{{
    "main_findings": "Any fact category",
    "methodologies": "methodology",
    "technical_approaches": "technical_approach",
    "reported_results": "reported_result",
    "limitations": "limitation",
    "research_gaps": "research_gap",
    "supporting_approaches": "supporting_approach"
}}

For example:
- FACT_007 with category "reported_result" MUST NOT appear
  in technical_approaches.
- FACT_010 with category "limitation" MUST NOT appear
  in technical_approaches.

Remove incorrect FACT_ID values rather than trying to force
them into another category.

Use these exact fields:
- main_findings
- methodologies
- technical_approaches
- reported_results
- limitations
- research_gaps
- relevance_to_question
- overall_summary
- evidence_quality_notes

Return empty lists for categories without relevant facts.

Return ONLY valid JSON matching the supplied output schema.
"""

        repaired_response = ollama_client.generate(
            repair_system_prompt,
            repair_user_prompt,
            output_format=ANALYSIS_OUTPUT_SCHEMA
        )

        print("\n" + "=" * 60)
        print("REPAIRED ANALYSIS MODEL RESPONSE")
        print("=" * 60)
        print(repaired_response)
        print("=" * 60 + "\n")

        try:
            repaired_analysis = parse_json_response(
                repaired_response
            )

        except (json.JSONDecodeError, ValueError) as error:
            print("Repair JSON parsing failed:", str(error))

            return {
                "agent": "Analysis Agent",
                "status": "invalid_response",
                "message": f"Repaired response contained invalid JSON: {error}",
                "raw_response": repaired_response,
                "sources": evidence
            }

        # Normalize repaired categories using verified Python evidence.
        repaired_analysis = normalize_analysis_categories(
            repaired_analysis,
            extracted_facts
        )

        # Validate repaired FACT_ID values.
        validation_errors = validate_structured_analysis(
            repaired_analysis,
            extracted_facts
        )

        if validation_errors:
            return {
                "agent": "Analysis Agent",
                "status": "fact_validation_failed",
                "message": (
                    "Analysis rejected because invalid FACT_ID values "
                    "or structural errors remained after repair."
                ),
                "validation_errors": validation_errors,
                "analysis": repaired_analysis,
                "sources": evidence
            }

        analysis = repaired_analysis

        print("FACT_ID validation and repair successful.")

    # Step 8: Convert FACT_ID values into claims and citations using Python.
    formatted_analysis = format_analysis_citations(
        analysis,
        extracted_facts
    )

    # Step 9: Return structured analysis.
    return {
        "agent": "Analysis Agent",
        "status": "completed",
        "research_question": research_question,
        "total_chunks_analyzed": len(chunks),
        "analysis": formatted_analysis,
        "sources": evidence
    }
