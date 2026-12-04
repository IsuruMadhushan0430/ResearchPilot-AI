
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
    "reported_results",
    "limitations",
    "research_gaps"
]

ANALYSIS_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "main_findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_numbers": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1
                    }
                },
                "required": ["claim", "source_numbers"]
            }
        },
        "methodologies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_numbers": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1
                    }
                },
                "required": ["claim", "source_numbers"]
            }
        },
        "technical_approaches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_numbers": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1
                    }
                },
                "required": ["claim", "source_numbers"]
            }
        },
        "reported_results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_numbers": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1
                    }
                },
                "required": ["claim", "source_numbers"]
            }
        },
        "limitations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_numbers": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1
                    }
                },
                "required": ["claim", "source_numbers"]
            }
        },
        "research_gaps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_numbers": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1
                    }
                },
                "required": ["claim", "source_numbers"]
            }
        },
        "relevance_to_question": {"type": "string"},
        "overall_summary": {"type": "string"},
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
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "methodology",
                            "technical_approach",
                            "application",
                            "reported_result",
                            "limitation",
                            "research_gap"
                        ]
                    },
                    "claim": {
                        "type": "string"
                    },
                    "evidence_quote": {
                        "type": "string"
                    }
                },
                "required": [
                    "category",
                    "claim",
                    "evidence_quote"
                ]
            }
        }
    },
    "required": ["facts"]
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
    evidence: list
) -> list:
    """Validate analysis structure, claims and source attribution."""

    errors = []

    if not isinstance(analysis, dict):
        return ["Analysis must be a JSON object."]

    valid_source_numbers = {
        item["source_number"] for item in evidence
    }

    total_claims = 0

    for field in CITATION_FIELDS:

        items = analysis.get(field)

        if not isinstance(items, list):
            errors.append(f"{field} must be a list.")
            continue

        for index, item in enumerate(items):

            if not isinstance(item, dict):
                errors.append(
                    f"{field}[{index}] must be an object."
                )
                continue

            claim = item.get("claim")
            source_numbers = item.get("source_numbers")

            if not isinstance(claim, str) or not claim.strip():
                errors.append(
                    f"{field}[{index}] has an invalid claim."
                )
                continue

            total_claims += 1

            if any(
                phrase in claim.lower()
                for phrase in PLACEHOLDER_PHRASES
            ):
                errors.append(
                    f"{field}[{index}] contains placeholder text."
                )

            if (
                not isinstance(source_numbers, list)
                or not source_numbers
            ):
                errors.append(
                    f"{field}[{index}] must contain source_numbers."
                )
                continue

            for source_number in source_numbers:

                if (
                    not isinstance(source_number, int)
                    or isinstance(source_number, bool)
                ):
                    errors.append(
                        f"{field}[{index}] contains a non-integer "
                        "source number."
                    )
                    continue

                if source_number not in valid_source_numbers:
                    errors.append(
                        f"{field}[{index}] references "
                        f"invalid SOURCE {source_number}."
                    )

    # Reject an analysis that extracts no research claims.
    if total_claims == 0:
        errors.append(
            "Analysis contains no research claims. "
            "Extract specific findings from the supplied evidence."
        )

    # Validate summary fields.
    for field in [
        "relevance_to_question",
        "overall_summary"
    ]:
        value = analysis.get(field)

        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"{field} must be a non-empty string."
            )

    # Validate evidence quality notes.
    notes = analysis.get("evidence_quality_notes")

    if not isinstance(notes, list):
        errors.append(
            "evidence_quality_notes must be a list."
        )
    else:
        for index, note in enumerate(notes):
            if not isinstance(note, str):
                errors.append(
                    f"evidence_quality_notes[{index}] "
                    "must be a string."
                )

    return errors

def format_analysis_citations(analysis: dict) -> dict:
    """
    Convert structured source numbers into citation strings.

    Example:
    {
        "claim": "YOLO detected hazardous zones.",
        "source_numbers": [1]
    }

    Becomes:
    "YOLO detected hazardous zones. [SOURCE 1]"
    """

    formatted_analysis = analysis.copy()

    for field in CITATION_FIELDS:

        formatted_items = []

        for item in analysis[field]:

            claim = item["claim"].strip()

            source_numbers = item["source_numbers"]

            # Remove duplicate source numbers while preserving order.
            unique_sources = list(dict.fromkeys(source_numbers))

            citations = " ".join(
                f"[SOURCE {number}]"
                for number in unique_sources
            )

            formatted_items.append(
                f"{claim} {citations}"
            )

        formatted_analysis[field] = formatted_items

    return formatted_analysis

def extract_evidence_facts(evidence: list[dict]) -> list[dict]:

    extracted_facts = []

    extraction_system_prompt = """
You are an academic research evidence extraction specialist.

Extract specific factual information from ONE research source.

Your job is to identify every relevant fact, not to write
a general summary.

Extract:

1. Research methodologies and study designs.
2. Named deep learning algorithms and models.
3. The exact application of each algorithm.
4. All numerical experimental results.
5. Technical and practical limitations.
6. Explicit research gaps.

IMPORTANT RULES:

- Read the complete source carefully.
- Extract specific named algorithms, not just general AI concepts.
- Preserve exact numerical values and their meaning.
- Do not omit precision, recall, accuracy or other metrics.
- Separate algorithms from their applications.
- PPE itself is not a deep learning algorithm.
- Detecting safety helmets is a computer vision application.
- Do not classify positive statements as limitations.
- Do not classify future research recommendations as experimental results.
- Do not invent facts.
- Do not include information absent from the source.
- Use concise, specific claims.
- Include all relevant facts, even if several belong to the same category.

EVIDENCE QUOTATION REQUIREMENTS:

- Every extracted fact MUST include an evidence_quote.
- evidence_quote must be copied word-for-word from the supplied source.
- Do not invent, rewrite, or combine quotations.
- The quotation must directly support the claim.
- Keep quotations reasonably short but sufficiently specific.
- If a fact cannot be supported by an exact quotation,
  do not extract that fact.

Return ONLY valid JSON matching the requested schema.
"""

    for item in evidence:

        print(
            f"Extracting facts from SOURCE "
            f"{item['source_number']}..."
        )

        extraction_user_prompt = f"""
SOURCE NUMBER: {item['source_number']}

PAPER:
{item['paper_title']}

PAGE:
{item['page_number']}

SOURCE TEXT:
{item['text'][:3500]}

Extract all relevant research facts from this source.

Pay special attention to:

- Named algorithms and deep learning models.
- What each algorithm is used to detect or recognize.
- Exact numerical performance measurements.
- Data and model limitations.
- Research gaps.

Do not summarize the entire paper.
Extract individual, evidence-supported facts.

Return the facts using the required JSON schema.
"""

        response = ollama_client.generate(
            extraction_system_prompt,
            extraction_user_prompt,
            output_format=EVIDENCE_EXTRACTION_SCHEMA
        )

        try:
            result = parse_json_response(response)

        except (json.JSONDecodeError, ValueError) as error:
            raise RuntimeError(
                f"Evidence extraction failed for SOURCE "
                f"{item['source_number']}: {error}"
            )

        if not isinstance(result, dict):
            raise RuntimeError(
                f"Invalid extraction response for SOURCE "
                f"{item['source_number']}."
            )

        facts = result.get("facts")

        if not isinstance(facts, list):
            raise RuntimeError(
                f"Missing facts list for SOURCE "
                f"{item['source_number']}."
            )

        for fact in facts:

            if not isinstance(fact, dict):
                continue

            category = fact.get("category")
            claim = fact.get("claim")
            evidence_quote = fact.get("evidence_quote")

            allowed_categories = (
                EVIDENCE_EXTRACTION_SCHEMA["properties"]
                ["facts"]["items"]["properties"]["category"]["enum"]
            )

            if (
                category not in allowed_categories
                or not isinstance(claim, str)
                or not claim.strip()
                or not isinstance(evidence_quote, str)
                or not evidence_quote.strip()
            ):
                continue

            # Verify that the quotation actually exists
            # in the original research source.

            normalized_quote = " ".join(
                evidence_quote.lower().split()
            )

            normalized_source = " ".join(
                item["text"].lower().split()
            )

            if normalized_quote not in normalized_source:

                print(
                    f"Rejected unsupported fact from SOURCE "
                    f"{item['source_number']}: {claim}"
                )

                continue

            extracted_facts.append({
                "category": category,
                "claim": claim.strip(),
                "evidence_quote": evidence_quote.strip(),
                "source_number": item["source_number"]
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

    evidence_text = ""

    for item in evidence:
        evidence_text += f"""
[ SOURCE {item['source_number']} ]

Paper: {item['paper_title']}
Paper ID: {item['paper_id']}
Page: {item['page_number']}

Evidence:
{item['text']}

==================================================
"""

    # Step 2.5: Extract individual facts from each source.

    print("\nStarting Evidence Extraction...")

    extracted_facts = extract_evidence_facts(evidence)

    extracted_facts_text = ""

    for fact in extracted_facts:
        extracted_facts_text += (
            f"[SOURCE {fact['source_number']}] "
            f"[{fact['category'].upper()}]\n"
            f"CLAIM: {fact['claim']}\n"
            f"EVIDENCE QUOTE: {fact['evidence_quote']}\n\n"
        )

    print("\nEXTRACTED RESEARCH FACTS:")
    print("=" * 60)
    print(extracted_facts_text)
    print("=" * 60)

    # Step 3: Define the structured output format.
    # These are empty lists intentionally.
    # Ollama must generate actual claims from the evidence.

    output_structure = """
{
    "main_findings": [],
    "methodologies": [],
    "technical_approaches": [],
    "reported_results": [],
    "limitations": [],
    "research_gaps": [],
    "relevance_to_question": "",
    "overall_summary": "",
    "evidence_quality_notes": []
}
"""

    # Step 4: Construct the analysis prompt.

    system_prompt = """
You are an expert academic research analysis assistant.

Your task is to extract specific research information
from the supplied evidence and answer the research question.

IMPORTANT: The supplied evidence contains actual research
findings. You must inspect it carefully before answering.

EVIDENCE ANALYSIS PROCEDURE:

1. Read every supplied SOURCE individually.

2. Extract all explicitly named deep learning models,
   algorithms, architectures and technical methods.

3. Give priority to specific technical names rather than
   generic descriptions of deep learning.

4. Extract every reported numerical measurement,
   including accuracy, precision, recall and other
   performance metrics.

5. Identify the exact application of each technique,
   such as:
   - Hazardous-zone detection.
   - PPE and safety helmet detection.
   - Unsafe activity recognition.
   - Worker action recognition.
   - Object detection and tracking.

6. Identify the specific limitations described in
   the evidence, including:
   - Insufficient training data.
   - Data quality problems.
   - Overfitting.
   - Data privacy and security.
   - Model complexity.
   - Expensive and time-consuming data annotation.
   - Labelling errors and noisy data.

7. Separate demonstrated techniques from general
   descriptions of AI and deep learning.

8. Extract research gaps explicitly identified
   by the authors.

9. Connect every extracted claim to its supporting
   SOURCE number.

10. Do not omit specific algorithms or numerical
    results when they are explicitly available
    in the supplied evidence.

Do not conclude that evidence lacks specific information
without carefully checking every source.

STRICT EVIDENCE RULES:

1. Use ONLY the supplied research evidence.
2. Never invent findings, statistics, results or conclusions.
3. Preserve numerical values and their original meaning.
4. Distinguish reported findings from interpretations.
5. Do not claim a method is more accurate unless evidence
   directly supports that conclusion.
6. Do not assume general manufacturing research is
   direct evidence of worker safety monitoring.
7. Report contradictions instead of guessing.
8. Do not include unsupported claims.
9. Use the EXTRACTED RESEARCH FACTS as a structured
   guide to the important findings.
10. Do not omit specific algorithms, applications,
    numerical results or limitations present in
    the extracted facts.
11. Verify each extracted fact against the original
    research evidence before including it.
12. Preserve the original SOURCE NUMBERS.

IMPORTANT SOURCE ATTRIBUTION RULES:

1. Every claim in the six citation fields must have
   a source_numbers array.
2. Use the SOURCE NUMBERS assigned to the evidence records.
3. SOURCE NUMBERS are not PDF page numbers.
4. Select sources whose text directly supports each claim.
5. Do not cite sources just because they discuss similar topics.
6. Do not use the same source for every claim unless justified.
7. Include multiple source numbers when appropriate.
8. Never invent source numbers.
9. If no evidence supports a claim, do not include it.

OUTPUT STRUCTURE:

The six citation fields must contain objects with exactly:

{
    "claim": "A specific research claim.",
    "source_numbers": [1]
}

The six fields are:

- main_findings
- methodologies
- technical_approaches
- reported_results
- limitations
- research_gaps

ADDITIONAL RULES:

1. Do not return empty lists for all six fields when
   the supplied evidence contains relevant findings.
2. Extract every relevant finding that can be supported.
3. Keep claims concise, specific and academically appropriate.
4. Do not repeat the same finding in multiple fields.
5. If a field genuinely has no supporting evidence,
   return an empty list for that field.
6. Do not confuse a paper's discussion of general AI
   with a demonstrated workplace safety application.
7. Do not describe missing information as a limitation
   unless the evidence supports that interpretation.

CATEGORY CLASSIFICATION RULES:

- main_findings:
  Important findings directly relevant to the research question.

- methodologies:
  Research methods, study designs and experimental procedures.

- technical_approaches:
  Specific algorithms, models, architectures and technical
  implementations.

- reported_results:
  Actual experimental outcomes, numerical measurements
  and reported performance.

- limitations:
  Technical, practical and methodological limitations.

- research_gaps:
  Areas requiring further research, explicitly identified
  or clearly supported by the evidence.

Do not place general background information under limitations.

Do not place proposed solutions under reported_results
unless the evidence reports actual results.

Do not confuse the use of PPE with a deep learning
technique. PPE is a safety measure; detecting PPE is
a possible computer vision application.

For relevance_to_question:
Explain how the retrieved evidence answers the question
and identify any aspects that remain insufficiently covered.

For overall_summary:
Summarize the most important supported findings.

For evidence_quality_notes:
Identify evidence limitations, such as a small number of
retrieved papers, incomplete coverage or limited experimental
results. Do not invent evidence-quality problems.

The supplied JSON structure is an EMPTY TEMPLATE.
Generate actual research claims. Never copy placeholder text.

Return ONLY valid JSON.
Do not use Markdown.
Do not include explanations outside the JSON object.
"""


    user_prompt = f"""
RESEARCH QUESTION:
{research_question}

ORIGINAL RESEARCH EVIDENCE:
{evidence_text}

EXTRACTED RESEARCH FACTS:
{extracted_facts_text}

Return your analysis using this exact JSON structure:

{output_structure}

Remember:

- Generate actual findings from the supplied research evidence.
- Do not copy generic placeholder sentences.
- Select source numbers based on the actual evidence text.
- Do not confuse source numbers with PDF page numbers.
- Do not invent numerical results.
- Do not include unsupported claims.
- Every claim must have a source_numbers array.
"""

    # Step 5: Ask Ollama to analyze the evidence.
    print("Analyzing research evidence with Ollama...")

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

    except (json.JSONDecodeError, ValueError):
        return {
            "agent": "Analysis Agent",
            "status": "invalid_response",
            "message": "Ollama returned an invalid JSON response.",
            "raw_response": response,
            "sources": evidence
        }

    # Step 6: Validate structured source attribution.
    citation_errors = validate_structured_analysis(
        analysis,
        evidence
    )

    # Step 7: Attempt one structured repair if validation fails.
    if citation_errors:

        print("Structured analysis validation failed.")
        print("Attempting one analysis repair...")


        repair_system_prompt = """
You are an expert academic research analysis correction assistant.

The previous analysis failed validation.

Your task is to re-read the ORIGINAL RESEARCH EVIDENCE
and produce a corrected analysis.

IMPORTANT:
Do not simply repeat the previous analysis.
Extract actual findings directly from the original evidence.

Read every SOURCE individually.

Identify:
- Specific research findings.
- Methods and deep learning models.
- Technical approaches.
- Reported numerical results.
- Limitations and challenges.
- Research gaps.

Do not claim that the evidence lacks specific information
without checking every supplied source.

STRICT RULES:

1. Use ONLY the original research evidence.
2. Remove unsupported claims.
3. Correct inaccurate numerical results.
4. Never invent findings or source numbers.
5. Every claim must be an object containing:
   - claim: a specific research claim.
   - source_numbers: valid integer source numbers.
6. Use sources that directly support each claim.
7. Do not confuse SOURCE NUMBERS with PDF page numbers.
8. Do not include citation strings inside claim text.
9. Do not copy generic placeholder sentences.
10. Do not return empty lists for all six fields when
    relevant findings exist in the evidence.

If a field genuinely has no supporting evidence,
return an empty list for that field.

Return the complete corrected JSON object.
Return ONLY valid JSON.
"""

        allowed_source_numbers = sorted({
            item["source_number"] for item in evidence
        })

        repair_user_prompt = f"""
You are correcting a research analysis that failed validation.

RESEARCH QUESTION:
{research_question}

AVAILABLE SOURCE NUMBERS:
{json.dumps(allowed_source_numbers)}

IMPORTANT SOURCE RULES:
1. You may ONLY use the source numbers listed above.
2. NEVER invent, guess, or create additional source numbers.
3. Every claim must be supported by the actual text of its cited sources.
4. If a claim cannot be supported, remove it.
5. Do not cite a source merely because it discusses a related topic.

ORIGINAL RESEARCH EVIDENCE:
{evidence_text}

PREVIOUS ANALYSIS:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

VALIDATION ERRORS:
{json.dumps(citation_errors, indent=2)}

REQUIRED JSON STRUCTURE:

{{
    "main_findings": [
        {{
            "claim": "A specific research finding.",
            "source_numbers": [1]
        }}
    ],
    "methodologies": [
        {{
            "claim": "A research methodology described in the evidence.",
            "source_numbers": [1]
        }}
    ],
    "technical_approaches": [
        {{
            "claim": "A specific technical approach described in the evidence.",
            "source_numbers": [1]
        }}
    ],
    "reported_results": [
        {{
            "claim": "A reported result with accurate numerical values.",
            "source_numbers": [1]
        }}
    ],
    "limitations": [
        {{
            "claim": "A limitation explicitly supported by the evidence.",
            "source_numbers": [1]
        }}
    ],
    "research_gaps": [
        {{
            "claim": "A research gap supported by the evidence.",
            "source_numbers": [1]
        }}
    ],
    "relevance_to_question": "Explain how the evidence relates to the research question.",
    "overall_summary": "Summarize the actual findings and limitations.",
    "evidence_quality_notes": [
        "A short note about the quality or coverage of the evidence."
    ]
}}

ADDITIONAL REQUIREMENTS:

- All six research analysis fields must contain lists of objects.
- Every object must contain a non-empty claim and source_numbers list.
- evidence_quality_notes must contain plain strings, NOT objects.
- relevance_to_question and overall_summary must be non-empty strings.
- Use only the available source numbers.
- Extract specific technical details where supported by the evidence.
- Preserve accurate numerical results.
- Do not create generic placeholder claims.
- Do not add unsupported information.

Return ONLY the complete corrected JSON object.
"""


        repaired_response = ollama_client.generate(
            repair_system_prompt,
            repair_user_prompt,
            output_format=ANALYSIS_OUTPUT_SCHEMA
        )

        try:
            repaired_analysis = parse_json_response(
                repaired_response
            )

        except (json.JSONDecodeError, ValueError) as error:
            print("\nJSON PARSING ERROR:")
            print(str(error))

            print("\nRAW REPAIRED OLLAMA RESPONSE:")
            print(repaired_response)

            return {
                "agent": "Analysis Agent",
                "status": "invalid_response",
                "message": f"Ollama returned invalid JSON: {error}",
                "raw_response": response,
                "sources": evidence
            }

        # Validate the repaired structured analysis.
        citation_errors = validate_structured_analysis(
            repaired_analysis,
            evidence
        )

        if citation_errors:
            return {
                "agent": "Analysis Agent",
                "status": "citation_validation_failed",
                "message": (
                    "Analysis rejected because structured analysis "
                    "requirements were not satisfied after repair."
                ),
                "validation_errors": citation_errors,
                "analysis": repaired_analysis,
                "sources": evidence
            }

        analysis = repaired_analysis

        print("Structured analysis repair successful.")

    # Step 8: Generate citation strings using Python.
    formatted_analysis = format_analysis_citations(
        analysis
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
