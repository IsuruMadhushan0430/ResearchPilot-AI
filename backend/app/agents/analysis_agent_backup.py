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

    Main findings include only concrete techniques, specific
    workplace safety applications, and reported results.
    """

    fact_lookup = {
        fact["fact_id"]: fact["category"]
        for fact in facts
        if isinstance(fact, dict)
        and "fact_id" in fact
    }

    category_mapping = {
        "methodologies": "methodology",
        "technical_approaches": "technical_approach",
        "supporting_approaches": "supporting_approach",
        "reported_results": "reported_result",
        "limitations": "limitation",
        "research_gaps": "research_gap"
    }

    # Specific technical methods worth highlighting as findings.
    specific_techniques = [
        "yolo",
        "fast-rcnn",
        "faster-rcnn",
        "object detection",
        "helmet detection",
        "hazardous zone",
        "non-hardhat",
        "object recognition",
        "object re-identification",
        "action recognition"
    ]

    main_finding_ids = []

    for fact in facts:

        if not isinstance(fact, dict):
            continue

        fact_id = fact.get("fact_id")
        category = fact.get("category")
        claim = fact.get("claim", "").lower()

        if not isinstance(fact_id, str):
            continue

        # Reported experimental results are always relevant.
        if category == "reported_result":
            main_finding_ids.append(fact_id)
            continue

        # Technical approaches must describe a specific technique
        # or an actual implementation, not a general definition.
        if category == "technical_approach":

            has_specific_technique = any(
                technique in claim
                for technique in specific_techniques
            )

            describes_actual_method = any(
                phrase in claim
                for phrase in [
                    "introduced a method",
                    "utilized the",
                    "employed the",
                    "used the",
                    "trained images",
                    "detect safety helmets",
                    "identifying instances"
                ]
            )

            if has_specific_technique or describes_actual_method:
                main_finding_ids.append(fact_id)

    analysis["main_findings"] = list(
        dict.fromkeys(main_finding_ids)
    )

    # Rebuild the remaining category arrays.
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
    import re

    text = re.sub(r"\s+", " ", sentence.lower()).strip()

    def matches(patterns):
        return any(re.search(pattern, text) for pattern in patterns)

    # 0. Exclude recommendation-only statements.
    # These should not be classified as research limitations.
    recommendation_patterns = [
        r"^\s*organizations must\b",
        r"^\s*organizations should\b",
        r"^\s*researchers should\b",
        r"^\s*researchers must\b",
        r"^\s*we recommend\b",
        r"^\s*it is recommended\b",
        r"^\s*it is suggested\b",
        r"^\s*one should\b",
        r"^\s*this can be achieved by\b",
        r"^\s*this should be achieved by\b",
        r"^\s*to overcome this challenge\b",
        r"^\s*to address this challenge\b",
        r"^\s*to mitigate this issue\b",
    ]

    if matches(recommendation_patterns):
        return None

    # 1. Reported results
    result_patterns = [
        r"\baverage precision\b",
        r"\baverage recall\b",
        r"\bprecision rate\b",
        r"\brecall rate\b",
        r"\baccuracy rate\b",
        r"\bf1[- ]score\b",
        r"\broc[- ]auc\b",
        r"\bauc\b",
        r"\brmse\b",
        r"\bmae\b",
        r"\bexperimental results\b",
        r"\bresults demonstrate\b",
        r"\bresults indicate\b",
        r"\bresults show\b",
        r"\bperformance evaluation\b",
        r"\boutperformed\b",
        r"\bstatistically significant improvement\b",
        r"\bachieved an accuracy\b",
        r"\bachieved a precision\b",
        r"\bachieved a recall\b",
    ]

    if matches(result_patterns):
        return "reported_result"

    # 2. Explicit research gaps
    # Generic recommendations for future work are excluded.
    research_gap_patterns = [
        r"\blimited number of studies\b",
        r"\blimited attention\b",
        r"\bno comprehensive (survey|assessment|review)\b",
        r"\black of (research|studies|evidence|investigation)\b",
        r"\blimited research\b",
        r"\bfew studies\b",
        r"\bunderexplored\b",
        r"\bremains unexplored\b",
        r"\bhas not been investigated\b",
        r"\bhas not been sufficiently studied\b",
        r"\bremains unclear\b",
        r"\bopen research question\b",
        r"\bno consensus\b",
        r"\bhas received relatively limited attention\b",
        r"\bhas received little attention\b",
        r"\bthere is a gap in\b",
        r"\bresearch gap\b",
        r"\bunaddressed research gap\b",
        r"\babsence of research\b",
        r"\babsence of studies\b",
    ]

    if matches(research_gap_patterns):
        return "research_gap"

    # 3. Supporting approaches
    # Check before limitations because solutions may mention
    # the problems they are designed to address.
    supporting_patterns = [
        r"\bdata augmentation\b",
        r"\bfeature extraction\b",
        r"\bfeature selection\b",
        r"\bhyperparameter tuning\b",
        r"\bregularization\b",
        r"\boptimization technique\b",
        r"\boptimization method\b",
        r"\bpreprocessing technique\b",
        r"\bpre-processing technique\b",
        r"\bnoise reduction\b",
        r"\bcompression technique\b",
        r"\bmodel compression\b",
        r"\btransfer learning\b",
        r"\bensemble learning\b",
        r"\battention mechanism\b",
        r"\btensor-train deep compression\b",
        r"\bttdc\b",
        r"\bmitigating overfitting\b",
        r"\breducing overfitting\b",
        r"\bimproving processing speed\b",
        r"\befficient feature learning\b",
    ]

    if matches(supporting_patterns):
        return "supporting_approach"

    # 4. Specific limitations and technical challenges
    limitation_patterns = [
        r"\blimitation(s)? of\b",
        r"\blimited by\b",
        r"\binsufficient availability\b",
        r"\binsufficient number of\b",
        r"\black of (data|resources|samples|information)\b",
        r"\bscarcity of\b",
        r"\bdata scarcity\b",
        r"\boverfitting\b",
        r"\bbias\b",
        r"\bdata privacy\b",
        r"\bprivacy and security\b",
        r"\bsecurity concern(s)?\b",
        r"\bhigh computational cost\b",
        r"\bcomputationally expensive\b",
        r"\btime-consuming\b",
        r"\bexpensive to\b",
        r"\bpoor generalization\b",
        r"\blow generalization\b",
        r"\bannotation error(s)?\b",
        r"\blabelling error(s)?\b",
        r"\blabeling error(s)?\b",
        r"\bdata inconsistency\b",
        r"\bdata silos\b",
        r"\binsufficient data\b",
        r"\bsmall dataset\b",
        r"\bsmall sample size\b",
        r"\bnot suitable for\b",
        r"\bfails to\b",
        r"\bdoes not address\b",
        r"\bdoes not consider\b",
        r"\bsystem disruptions\b",
        r"\bhuman errors\b",
        r"\bhardware failures\b",
        r"\bdata quality\b.*\b(adversely|negatively|affect|impact|degrad)\b",
        r"\b(adversely|negatively) affect\b",
        r"\bdegrad(e|es|ed|ing)\b.*\bperformance\b",
        r"\breduced model accuracy\b",
        r"\bremains a challenge\b",
        r"\bsubstantial challenge\b",
        r"\bsignificant challenge\b",
        r"\bdifficult to\b",
        r"\bchallenging due to\b",
    ]

    if matches(limitation_patterns):
        return "limitation"

    # 5. Research methodology and study design
    methodology_patterns = [
        r"\bmethodology\b",
        r"\bmethodological approach\b",
        r"\bwe conducted\b",
        r"\bthis study conducted\b",
        r"\bthe study conducted\b",
        r"\bwe performed\b",
        r"\bwe investigated\b",
        r"\bwe evaluated\b",
        r"\bwe analyzed\b",
        r"\bwe analysed\b",
        r"\bwe collected\b",
        r"\bwe employed\b",
        r"\bwe used\b",
        r"\bthe study uses\b",
        r"\bthe study used\b",
        r"\bthe study employs\b",
        r"\bthe study employed\b",
        r"\bdata were collected\b",
        r"\bdata was collected\b",
        r"\bexperimental design\b",
        r"\bexperimental study\b",
        r"\bcase study\b",
        r"\bsystematic review\b",
        r"\bliterature review\b",
        r"\bmeta-analysis\b",
        r"\bmeta analysis\b",
        r"\bsurvey study\b",
        r"\bquestionnaire\b",
        r"\binterview(s)?\b",
        r"\bqualitative research\b",
        r"\bquantitative research\b",
        r"\bmixed-methods\b",
        r"\bmixed methods\b",
        r"\bcross-validation\b",
        r"\bk-fold validation\b",
        r"\brandomized controlled trial\b",
        r"\bcontrolled experiment\b",
        r"\bsimulation-based study\b",
        r"\bparticipants were\b",
        r"\bsample consisted of\b",
        r"\bdataset was used\b",
        r"\b(the paper|this paper|the study|this study) conducts a (comprehensive )?(survey|review)\b",
        r"\b(the paper|this paper|the study|this study) presents a (comprehensive )?(survey|review)\b",
        r"\bcomprehensive survey\b",
        r"\bnarrative review\b",
        r"\bscoping review\b",
        r"\bsurvey of previous studies\b",
        r"\breview of previous studies\b",
        r"\bthe review commences\b",
    ]

    if matches(methodology_patterns):
        return "methodology"

    # 6. Technical approaches, models, algorithms and architectures
    technical_patterns = [
        r"\bneural network(s)?\b",
        r"\bconvolutional neural network(s)?\b",
        r"\bcnn(s)?\b",
        r"\brecurrent neural network(s)?\b",
        r"\brnn(s)?\b",
        r"\blstm\b",
        r"\bgru\b",
        r"\btransformer(s)?\b",
        r"\bbert\b",
        r"\bgpt\b",
        r"\bautoencoder(s)?\b",
        r"\bgan(s)?\b",
        r"\bgraph neural network(s)?\b",
        r"\bgnn(s)?\b",
        r"\brandom forest\b",
        r"\bsupport vector machine(s)?\b",
        r"\bsvm\b",
        r"\bdecision tree(s)?\b",
        r"\bk-means\b",
        r"\bclustering algorithm\b",
        r"\breinforcement learning\b",
        r"\byolo\b",
        r"\bfast[- ]rcnn\b",
        r"\bobject detection\b",
        r"\bclassification algorithm\b",
        r"\bregression model\b",
        r"\bpredictive model\b",
        r"\bproposed algorithm\b",
        r"\bproposed model\b",
        r"\bproposed framework\b",
        r"\bmodel architecture\b",
        r"\bobject recognition\b",
        r"\baction recognition\b",
        r"\bobject re-identification\b",
        r"\bobject reidentification\b",
        r"\bfeature learning\b",
        r"\bdeep learning-based\b",
        r"\bdeep neural network(s)?\b",
    ]

    if matches(technical_patterns):
        return "technical_approach"

    # 7. Applications and practical use cases
    application_patterns = [
        r"\bapplied to\b",
        r"\bapplication of\b",
        r"\bused for\b",
        r"\bused in\b",
        r"\bdesigned for\b",
        r"\bdeveloped for\b",
        r"\bdeployed in\b",
        r"\bimplemented in\b",
        r"\breal-world application\b",
        r"\bclinical diagnosis\b",
        r"\bdisease detection\b",
        r"\bmedical diagnosis\b",
        r"\bimage classification\b",
        r"\bsentiment analysis\b",
        r"\bnatural language processing\b",
        r"\bobject tracking\b",
        r"\bworkplace safety\b",
        r"\bsafety monitoring\b",
        r"\bworkplace surveillance\b",
        r"\bhazardous zone\b",
        r"\bsafety helmet\b",
        r"\bnon-hardhat\b",
        r"\bcybersecurity\b",
        r"\bfraud detection\b",
        r"\bcrop monitoring\b",
        r"\btraffic prediction\b",
    ]

    if matches(application_patterns):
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
        if not re.match(r'^[\s"\(\[]*[A-Z]', sentence):
            continue

        # Avoid very short fragments and long contaminated passages.
        if len(sentence) < 45 or len(sentence) > 400:
            continue

        # Reject document titles and generic author commentary.
        excluded_phrases = [
            "application of automated intelligent",
            "acknowledgment",
            "however, we have discussed the employment of deep learning"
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


    # Step 8: Generate focused academic summaries.
    # Uses verified facts directly without another Ollama request.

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
        """Retrieve facts belonging to selected categories."""

        if isinstance(categories, str):
            categories = [categories]

        normalized_categories = {
            category.upper() for category in categories
        }

        return [
            fact
            for fact in extracted_facts
            if fact.get("category", "").upper()
            in normalized_categories
        ]

    def build_fact_paragraph(facts):
        """Build a paragraph without duplicate facts."""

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
    # 2. Retrieve facts by category
    # --------------------------------------------------

    technical_facts = get_facts_by_category(
        "TECHNICAL_APPROACH"
    )

    result_facts = get_facts_by_category(
        "REPORTED_RESULT"
    )

    supporting_facts = get_facts_by_category(
        "SUPPORTING_APPROACH"
    )

    limitation_facts = get_facts_by_category(
        "LIMITATION"
    )

    gap_facts = get_facts_by_category(
        "RESEARCH_GAP"
    )

    # --------------------------------------------------
    # 3. Select concrete findings for the synthesis
    # --------------------------------------------------

    # Use the main_findings selected by the normalization step.
    # This prevents general background facts from dominating
    # the academic synthesis.

    main_finding_ids = set(
        analysis.get("main_findings", [])
    )

    selected_approach_facts = [
        fact
        for fact in extracted_facts
        if fact.get("fact_id") in main_finding_ids
        and fact.get("category", "").upper()
        != "REPORTED_RESULT"
    ]

    # Fallback for cases where main_findings is empty.
    if not selected_approach_facts:

        relevant_keywords = [
            "object detection",
            "object recognition",
            "object re-identification",
            "action recognition",
            "helmet detection",
            "yolo",
            "fast-rcnn",
            "faster-rcnn",
            "hazardous zone",
            "perilous area",
            "non-hardhat"
        ]

        selected_approach_facts = [
            fact
            for fact in technical_facts
            if any(
                keyword in fact.get("claim", "").lower()
                for keyword in relevant_keywords
            )
        ]

    # --------------------------------------------------
    # 4. Remove recommendations from limitation summaries
    # --------------------------------------------------

    # Recommendations are not necessarily research limitations.
    # Keep them in the original extracted facts, but exclude
    # them from the academic limitation summary.

    recommendation_phrases = [
        "organizations must",
        "organizations should",
        "must actively strive",
        "should actively strive"
    ]

    synthesis_limitations = [
        fact
        for fact in limitation_facts
        if not any(
            phrase in fact.get("claim", "").lower()
            for phrase in recommendation_phrases
        )
    ]

    # --------------------------------------------------
    # 5. Generate relevance to the research question
    # --------------------------------------------------

    relevance_sections = [
        (
            f"The retrieved evidence addresses the research question: "
            f"'{research_question}'"
        )
    ]

    approach_paragraph = build_fact_paragraph(
        selected_approach_facts
    )

    if approach_paragraph:
        relevance_sections.append(
            "The reviewed literature identifies the following "
            "techniques and workplace safety applications: "
            + approach_paragraph
        )

    result_paragraph = build_fact_paragraph(result_facts)

    if result_paragraph:
        relevance_sections.append(
            "Reported results from the reviewed studies: "
            + result_paragraph
        )

    supporting_paragraph = build_fact_paragraph(
        supporting_facts
    )

    if supporting_paragraph:
        relevance_sections.append(
            "Supporting techniques proposed to address "
            "identified technical challenges: "
            + supporting_paragraph
        )

    limitation_paragraph = build_fact_paragraph(
        synthesis_limitations
    )

    if limitation_paragraph:
        relevance_sections.append(
            "Identified technical and operational limitations: "
            + limitation_paragraph
        )

    gap_paragraph = build_fact_paragraph(gap_facts)

    if gap_paragraph:
        relevance_sections.append(
            "Research gaps identified in the literature: "
            + gap_paragraph
        )

    deterministic_relevance = "\n\n".join(
        relevance_sections
    )

    # --------------------------------------------------
    # 6. Generate the overall academic summary
    # --------------------------------------------------

    summary_sections = []

    # Techniques and applications.

    if approach_paragraph:
        summary_sections.append(
            "Techniques and Applications\n"
            + approach_paragraph
        )

    # Reported results.

    if result_paragraph:
        summary_sections.append(
            "Reported Results\n"
            "The following results are reported in the "
            "reviewed literature. They should not be interpreted "
            "as experiments conducted by the review authors.\n"
            + result_paragraph
        )

    # Supporting approaches.

    if supporting_paragraph:
        summary_sections.append(
            "Supporting Approaches\n"
            + supporting_paragraph
        )

    # Limitations.

    if limitation_paragraph:
        summary_sections.append(
            "Limitations\n"
            + limitation_paragraph
        )

    # Research gaps.

    if gap_paragraph:
        summary_sections.append(
            "Research Gaps\n"
            + gap_paragraph
        )

    deterministic_summary = "\n\n".join(
        summary_sections
    )

    # --------------------------------------------------
    # 7. Generate evidence quality notes
    # --------------------------------------------------

    evidence_quality_notes = []

    distinct_papers = {
        item.get("paper_id")
        for item in evidence
        if item.get("paper_id") is not None
    }

    if len(distinct_papers) == 1:

        evidence_quality_notes.append(
            "The retrieved evidence comes from a single "
            "research paper. Multiple passages from the same "
            "paper do not represent independent publications."
        )

    elif len(distinct_papers) > 1:

        evidence_quality_notes.append(
            f"The retrieved evidence includes "
            f"{len(distinct_papers)} distinct research papers."
        )

    if not selected_approach_facts:

        evidence_quality_notes.append(
            "No sufficiently specific technical approaches "
            "were identified in the selected evidence."
        )

    if not result_facts:

        evidence_quality_notes.append(
            "No explicitly classified reported results "
            "were identified."
        )

    if not synthesis_limitations:

        evidence_quality_notes.append(
            "No clearly identified technical or operational "
            "limitations were available for the synthesis."
        )

    if not gap_facts:

        evidence_quality_notes.append(
            "No explicitly classified research gaps "
            "were identified."
        )

    if not evidence_quality_notes:

        evidence_quality_notes.append(
            "The retrieved evidence contains technical "
            "approaches, reported findings and limitations. "
            "Its coverage should be evaluated against the "
            "number and diversity of retrieved publications."
        )

    # --------------------------------------------------
    # 8. Save the generated synthesis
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
