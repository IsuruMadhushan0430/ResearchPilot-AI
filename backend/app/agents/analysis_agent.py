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

    Main findings are selected from research methods, analytical
    approaches and reported results without assuming a particular
    research domain or application area.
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

    # Select domain-independent findings. The evidence categories
    # determine relevance; no fixed list of domain-specific keywords
    # is required.
    main_finding_ids = [
        fact["fact_id"]
        for fact in facts
        if isinstance(fact, dict)
        and isinstance(fact.get("fact_id"), str)
        and fact.get("category") in {
            "methodology",
            "technical_approach",
            "supporting_approach",
            "reported_result"
        }
    ]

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
    """Classify explicit research evidence while rejecting weak keyword matches."""

    text = re.sub(r"\s+", " ", sentence.lower()).strip()
        # Exclude general descriptions of a review paper's scope.
    # These do not identify a specific technical approach.
    if re.search(
        r"^\s*the paper conducts a comprehensive survey\b",
        text
    ):
        return None

    def matches(patterns):
        return any(re.search(pattern, text) for pattern in patterns)

    # Reject recommendations and acknowledgement statements.
    recommendation_patterns = [
        r"^\s*(organizations|researchers|industries|companies)\s+(should|must)\b",
        r"^\s*we recommend\b",
        r"^\s*it is recommended\b",
        r"^\s*it is suggested\b",
        r"^\s*future researchers should\b",
        r"^\s*to overcome\b",
        r"^\s*to address\b",
        r"^\s*to mitigate\b",
        r"^\s*in addition, we would like to thank\b",
        r"^\s*we would like to thank\b",
    ]

    if matches(recommendation_patterns):
        return None

    # A positive statement about overcoming a limitation is not itself
    # evidence of a limitation.
    positive_limitation_patterns = [
        r"\b(?:help|helps|helped|can|could|may)\s+overcome\s+"
        r"(?:the\s+)?limitations?\b",
        r"\bovercoming\s+(?:the\s+)?limitations?\b",
        r"\baddress(?:es|ed|ing)?\s+(?:the\s+)?limitations?\b",
        r"\bmitigat(?:e|es|ed|ing)\s+(?:the\s+)?limitations?\b",
        r"\breduc(?:e|es|ed|ing)\s+(?:the\s+)?limitations?\b",
        # Positive detection performance is not a limitation.
        r"\b(?:minimal|few|no|low)\s+false positives?\b",
        r"\b(?:minimal|few|no|low)\s+false negatives?\b",
        r"\b(?:reduced|reduces|reducing)\s+false positives?\b",
        r"\b(?:reduced|reduces|reducing)\s+false negatives?\b",
        # A technique that mitigates overfitting describes a benefit.
        r"\bmitigat(?:e|es|ed|ing)\s+overfitting"
        r"(?:\s+concerns?)?\b",
    ]

    if matches(positive_limitation_patterns):
        return None

    # 1. Explicit research gaps.
    research_gap_patterns = [
        r"\black of (research|studies|evidence|investigation)\b",
        r"\blimited research\b",
        r"\bfew studies\b",
        r"\bunderexplored\b",
        r"\bremains unexplored\b",
        r"\bhas not been investigated\b",
        r"\bhas not been sufficiently studied\b",
        r"\bremains unclear\b",
        r"\bno consensus\b",
        r"\blimited number of studies\b",
        r"\babsence of (research|studies)\b",
        r"\bresearch gap\b",
        r"\bhas received little attention\b",
        r"\bhas received relatively limited attention\b",
        r"\bhas received limited attention\b",
        r"\brelatively few studies\b",
    ]

    if matches(research_gap_patterns):
        return "research_gap"

    # 2. Reported results.
    # These patterns include quantitative results and explicit comparisons.
    result_patterns = [
        r"\baccuracy of\s*\d+(?:\.\d+)?\s*%?",
        r"\bprecision of\s*\d+(?:\.\d+)?\s*%?",
        r"\brecall of\s*\d+(?:\.\d+)?\s*%?",
        r"\bf1[- ]score\b",
        r"\bmean average precision\b",
        r"\baverage precision\b",
        r"\baverage recall\b",
        r"\broc[- ]auc\b",
        r"\brmse\b",
        r"\bmae\b",
        r"\b\d+(?:\.\d+)?\s*fps\b",
        r"\bexperimental results\b",
        r"\bperformance evaluation\b",
        r"\bresults demonstrate\b",
        r"\bresults indicate\b",
        r"\bresults show\b",
        r"\bachieved an accuracy\b",
        r"\bachieved a precision\b",
        r"\bachieved a recall\b",
        r"\bachieved (?:the )?(?:highest|lowest|best|better)\b",
        r"\boutperformed\b",
        r"\bperformed better than\b",
        r"\bbetter performance than\b",
        r"\b(?:higher|lower|improved) (?:accuracy|precision|recall|"
        r"performance|f1|map)\b",
        r"\b(?:best|highest|lowest) (?:accuracy|precision|recall|"
        r"performance|f1|map)\b",
        r"\bmodel achieved\b",
        r"\bmodels achieved\b",
        r"\bmodel obtained\b",
        r"\bmodels obtained\b",
        r"\b(?:better|worse|higher|lower) results than\b",
        r"\b(?:gave|showed|produced) better results\b",
        r"\bfindings? (?:indicate|indicates|indicated|show|shows|showed|reveal|reveals|revealed|suggest|suggests|suggested)\b",
        r"\bresults? (?:suggest|suggests|suggested|reveal|reveals|revealed)\b",
        r"\bthe analysis (?:revealed|showed|indicated|identified)\b",
        r"\bthe study found that\b",
        r"\bparticipants reported that\b",
        r"\bthere was a statistically significant\b",
        r"\bthere were statistically significant\b",
        r"\bno significant (?:difference|association|effect|relationship)\b",
        r"\ba significant (?:difference|association|effect|relationship)\b",
        r"\bevidence suggests that\b",
    ]

    # Reject vague statements that mention results without reporting
    # an actual finding.
    vague_result_patterns = [
        r"^these results show us how important\b",
        r"^these results highlight the importance of\b",

        # General descriptions of deep learning capabilities
        # are not experimental results from the current study.
        r"^unlike traditional (?:cv|computer vision) techniques\b",
        r"\bdl makes it possible for .* to achieve higher accuracy\b",
    ]

    if matches(vague_result_patterns):
        return None

    if matches(result_patterns):
        return "reported_result"

    # 3. Explicit limitations and technical challenges.
    # Avoid treating every occurrence of the word "limitation" as negative.
    limitation_patterns = [
        r"\blimited by\b",
        r"\black of (?:data|resources|samples|information|training data)\b",
        r"\binsufficient (?:data|samples|resources|training data)\b",
        r"\bdata scarcity\b",
        r"\bsmall (?:dataset|sample size)\b",
        r"\boverfitting\b",
        r"\bpoor generalization\b",
        r"\bcomputationally expensive\b",
        r"\bhigh computational cost\b",
        r"\btime-consuming\b",
        r"\bdata privacy\b",
        r"\bprivacy and security\b",
        r"\bsecurity concerns?\b",
        r"\bannotation errors?\b",
        r"\blabel(?:l)?ing errors?\b",
        r"\bdata inconsistency\b",
        r"\bnot suitable for\b",
        r"\bfails to\b",
        r"\bdoes not address\b",
        r"\bdoes not consider\b",
        r"\bremains a challenge\b",
        r"\bsignificant challenge\b",
        r"\bsubstantial challenge\b",
        r"\bpoor performance\b",
        r"\breduced (?:model )?accuracy\b",
        r"\bnegatively affects?\b",
        r"\badversely affects?\b",
        r"\bfalse positives?\b",
        r"\bfalse negatives?\b",
        r"\baccuracy decreases?\b",
        r"\bperformance decreases?\b",
        r"\bperformance is reduced\b",
        r"\bsmall sample size\b",
        r"\bsampling bias\b",
        r"\bselection bias\b",
        r"\bresponse bias\b",
        r"\bmeasurement error\b",
        r"\bmissing data\b",
        r"\bconfounding factor\b",
        r"\black of external validity\b",
        r"\blimited generalizability\b",
        r"\bpoor generalisability\b",
        r"\blimited follow[- ]up\b",
        r"\black of replication\b",
        r"\bnot representative\b",
        r"\bwas limited to\b",
        r"\bonly one .* (?:scenario|dataset|case|environment)\b",
        r"\bfurther increased the (?:precision|accuracy|recall)\b",
    ]

    # Exclude statements describing why automation is useful.
    # These are motivations, not limitations of the proposed study.
    limitation_context_exclusions = [
        r"\bmanual video surveillance requires\b.*"
        r"\b(?:tedious|time-consuming)\b",

        r"\btime-consuming to track\b.*"
        r"\bwe used\b.*\bto speed\b",
    ]

    if matches(limitation_context_exclusions):
        return None

    # Exclude statements describing why automation is useful.
    # These are motivations, not limitations of the proposed study.
    limitation_context_exclusions = [
        r"\bmanual video surveillance requires\b.*\b(?:tedious|time-consuming)\b",
        r"\btime-consuming to track\b.*\bwe used\b.*\bto speed\b",
    ]

    if matches(limitation_context_exclusions):
        return None

    if matches(limitation_patterns):
        return "limitation"

    # 4. Technical approaches.
    # A model or technique must be connected to an actual research action.
    technical_patterns = [
        r"\bconvolutional neural networks?\b",
        r"\bneural networks?\b",
        r"\brecurrent neural networks?\b",
        r"\bcnn\b",
        r"\brnn\b",
        r"\blstm\b",
        r"\bgru\b",
        r"\btransformers?\b",
        r"\bautoencoders?\b",
        r"\brandom forest\b",
        r"\bsupport vector machines?\b",
        r"\bdecision trees?\b",
        r"\breinforcement learning\b",
        r"\byolo(?:v\d+)?\b",
        r"\bfaster[- ]rcnn\b",
        r"\bfast[- ]rcnn\b",
        r"\bobject detection\b",
        r"\bobject recognition\b",
        r"\bobject tracking\b",
        r"\baction recognition\b",
        r"\bdeep learning\b",
        r"\btransfer learning\b",
        r"\bfeature extraction\b",
        r"\bfeature selection\b",
        r"\bdata augmentation\b",
        r"\battention mechanism\b",
        r"\bproposed (?:algorithm|model|framework|architecture)\b",
        r"\bcomputer vision\b",
        r"\bpose estimation\b",
        r"\bsemantic segmentation\b",
        r"\bregression analysis\b",
        r"\blogistic regression\b",
        r"\blinear regression\b",
        r"\btime[- ]series analysis\b",
        r"\bthematic analysis\b",
        r"\bcontent analysis\b",
        r"\bsentiment analysis\b",
        r"\bmeta[- ]analysis\b",
        r"\bsystematic review\b",
        r"\bstructural equation model(?:ing|ling)?\b",
        r"\bprincipal component analysis\b",
        r"\bcluster analysis\b",
        r"\bstatistical model(?:ling|ing)?\b",
        r"\beconometric model(?:ling|ing)?\b",
        r"\bmathematical model(?:ling|ing)?\b",
        r"\boptimization model\b",
        r"\bfinite element analysis\b",
        r"\bgeospatial analysis\b",
        r"\bnetwork analysis\b",
        r"\bdiscourse analysis\b",
        r"\bgrounded theory\b",
        r"\bethnograph(?:y|ic)\b",
        r"\bphenomenological analysis\b",
        r"\bcase study approach\b",
        r"\bconceptual framework\b",
        r"\btheoretical framework\b",
    ]

    technical_action_patterns = [
        r"\b(?:we|the study|this study|the system|the model|"
        r"the proposed system|the proposed framework|"
        r"the proposed method|they|researchers)\s+"
        r"(?:used|uses|utilized|utilises|utilizes|employed|"
        r"implemented|integrated|applied|developed|proposed|"
        r"designed|trained|evaluated|compared|adopted|"
        r"processed|analyzed|analysed|detected|classified|"
        r"recognised|recognized|identified|combined)\b",
        r"\b(?:was|were)\s+(?:used|utilized|employed|"
        r"implemented|integrated|applied|trained|evaluated)\b",
        r"\busing\s+(?:the\s+)?[a-z][a-z0-9 /&()_-]{1,70}\b",
    ]

    if matches(technical_patterns) and matches(technical_action_patterns):
        return "technical_approach"

    # 5. Study methodology and design.
    # Require an actual study procedure rather than a heading or
    # a generic reference to a literature review.
    methodology_patterns = [
        r"\bthe researchers? (?:collected|gathered|obtained|"
        r"acquired|annotated|labeled|labelled|prepared|"
        r"processed|divided|split|selected)\b",

        r"\bthe authors? (?:collected|gathered|obtained|"
        r"acquired|annotated|labeled|labelled|prepared|"
        r"processed|divided|split|selected)\b",

        r"\bimages? (?:were|was) (?:collected|gathered|"
        r"obtained|annotated|labeled|labelled)\b",

        r"\bthe dataset (?:was|were) (?:collected|created|"
        r"prepared|annotated|divided|split)\b",
        r"\bwe conducted\b",
        r"\bwe carried out\b",
        r"\bthis study (?:conducted|investigated|evaluated|examined)\b",
        r"\bthe study (?:conducted|investigated|evaluated|employed|used)\b",
        r"\bwe (?:investigated|evaluated|analyzed|analysed|"
        r"collected|employed|compared)\b",
        r"\bdata were collected\b",
        r"\bdata was collected\b",
        r"\bexperimental design\b",
        r"\bcase study (?:was )?conducted\b",
        r"\bpilot case study (?:was )?conducted\b",
        r"\bcase study was implemented\b",
        r"\bframework (?:was )?validated\b",
        r"\bframework (?:was )?developed\b",
        r"\bresults of the case study were analyzed\b",
        r"\bresults of the case study were analysed\b",
        r"\bquestionnaire was conducted\b",
        r"\binterviews? were conducted\b",
        r"\bparticipants were\b",
        r"\bsample consisted of\b",
        r"\bdataset was used\b",
        r"\bdataset consisted of\b",
        r"\bwe used a dataset\b",
        r"\bthe dataset contained\b",
        r"\bthis survey (?:examines|investigates|reviews|analyzes|analyses)\b",
        r"\bthe paper (?:presents|conducts) a comprehensive survey\b",
        r"\b(?:qualitative|quantitative|mixed[- ]methods?) research design\b",
        r"\b(?:cross[- ]sectional|longitudinal|cohort|case[- ]control) study\b",
        r"\b(?:randomized|randomised) controlled trial\b",
        r"\b(?:systematic|scoping) review (?:was|were) conducted\b",
        r"\bmeta[- ]analysis (?:was|were) conducted\b",
        r"\bthematic analysis (?:was|were) performed\b",
        r"\bcontent analysis (?:was|were) performed\b",
        r"\bregression analysis (?:was|were) performed\b",
        r"\bstatistical analysis (?:was|were) performed\b",
        r"\bsemi[- ]structured interviews? (?:were|was) conducted\b",
        r"\b(?:researchers?|authors?) conducted (?:semi[- ]structured )?interviews?\b",
        r"\b(?:researchers?|authors?) conducted focus groups?\b",
        r"\bfocus groups? (?:were|was) conducted\b",
        r"\bparticipants were recruited\b",
        r"\bthe sample included\b",
        r"\bdata were analyzed using\b",
        r"\bdata were analysed using\b",
        r"\b(?:a|the) qualitative approach was adopted\b",
        r"\b(?:a|the) quantitative approach was adopted\b",
        r"\b(?:a|the) mixed[- ]methods? approach was adopted\b",
        r"\bthe study adopted a (?:case study|survey|experimental) design\b",
        r"\b(?:a|the) survey was conducted\b",
        r"\bwe conducted a survey\b",
        r"\bsurvey data were collected\b",
        r"\barchival data were analyzed\b",
        r"\barchival data were analysed\b",
        r"\bcomparative analysis was conducted\b",
        r"\bliterature review was conducted\b",
        r"\bsystematic literature review was conducted\b",
        r"\baction research was conducted\b",
        r"\bparticipant observation was conducted\b",
        r"\bfield experiment was conducted\b",
        r"\blaboratory experiment was conducted\b",
        r"\bdelphi method was used\b",
        r"\bdoctrinal legal research\b",
    ]

    # Exclude background descriptions of previous studies.
    # These statements do not describe the methodology of the current paper.
    methodology_context_exclusions = [
        r"^\s*according to the study conducted by\b",
        r"^\s*the types of injuries in the study conducted by\b",
    ]

    if matches(methodology_context_exclusions):
        return None

    if matches(methodology_patterns):
        return "methodology"


    # 6. Supporting approaches.
    supporting_patterns = [
        r"\bdata augmentation\b",
        r"\bfeature extraction\b",
        r"\bfeature selection\b",
        r"\bhyperparameter tuning\b",
        r"\bregularization\b",
        r"\bnoise reduction\b",
        r"\bmodel compression\b",
        r"\btransfer learning\b",
        r"\bensemble learning\b",
        r"\battention mechanism\b",
        r"\boptimization technique\b",
    ]

    if matches(supporting_patterns) and matches(technical_action_patterns):
        return "supporting_approach"

    return None

def classify_evidence_origin(
    sentence: str,
    section_origin: str = "unclear"
) -> str:
    text = re.sub(r"\s+", " ", sentence.lower()).strip()

    # Strong indicators that the sentence describes this paper's own work.
    current_study_patterns = [
        r"\bwe (?:trained|conducted|carried out|performed|"
        r"collected|created|curated|developed|implemented|"
        r"evaluated|tested|used|proposed|designed)\b",

        r"\bour dataset\b",
        r"\bour proposed\b",
        r"\bdataset we (?:created|curated|collected|prepared)\b",
        r"\bcurrent dataset\b",
        r"\bdataset we used\b",
        r"\bwe created\b",
        r"\bwe curated\b",
    ]

    if any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in current_study_patterns
    ):
        return "current_study"

    # Strong indicators that the claim describes another publication.
    previous_study_patterns = [
        r"\bin another study\b",
        r"\bin a study published\b",
        r"\bin the study published\b",
        r"\bin this study by\b",
        r"\baccording to (?:the )?(?:previous|earlier) study\b",
        r"\bprevious studies\b",
        r"\bprior studies\b",
        r"\bprevious research\b",
        r"\bprior research\b",
        r"\bthe study by\b",
        r"\bstudies by\b",
        r"\bthe work of\b",
        r"\bet al\.\s*(?:\(|,)",
        r"\b[a-z][a-z-]+(?:\s+[a-z][a-z-]+)?\s+et al\.",
        r"\ba paper published in\b",
        r"\ban article published in\b",
        r"\baccording to the research team\b",
        r"\b(?:evaluations?|benchmarks?)\s+on\s+"
        r"(?:the\s+)?(?:ms\s+)?coco\s+dataset\b",
    ]

    if any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in previous_study_patterns
    ):
        return "previous_study"

    # Numbered citations at the end usually identify a previous publication.
    if re.search(
        r"\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]\s*[.!?]?$",
        text
    ):
        return "previous_study"

    if section_origin in {"current_study", "previous_study"}:
        return section_origin

    return "unclear"

def extract_candidate_sentences(source_text: str):
    """Extract complete, reasonably clean and relevant research evidence."""

    if not isinstance(source_text, str) or not source_text.strip():
        return []

    cleaned_text = source_text

        # Preserve research section context before removing headings.
    section_headings = [
        (
            r"literature review|related work|background",
            "previous_study"
        ),
        (
            r"research methodology|materials and methods|"
            r"methodology|experimental setup|"
            r"research design|experiments",
            "current_study"
        ),
        (
            r"results and discussion|experimental results|"
            r"results|discussion",
            "current_study"
        ),
        (
            r"conclusions?|future work",
            "current_study"
        ),
    ]

    for heading_pattern, origin in section_headings:

        marker = f" SECTION_CONTEXT_{origin.upper()} "

        heading_regex = (
            r"(?im)(?:^\s*|\b\d+(?:\.\d+)*\.?\s*)"
            r"(?:"
            + heading_pattern
            + r")"
            r"\s*(?=\n|[A-Z])"
        )

        cleaned_text = re.sub(
            heading_regex,
            marker,
            cleaned_text,
            flags=re.IGNORECASE
        )

    # Remove figure and table captions.
    cleaned_text = re.sub(
        r"(?im)^\s*(figure|fig\.|table)\s*\d+[\s.:].*$",
        "",
        cleaned_text
    )

    # Remove standalone page numbers.
    cleaned_text = re.sub(
        r"(?m)^\s*\d{1,3}\s*$",
        "",
        cleaned_text
    )

    # Remove standalone section headings.
    cleaned_text = re.sub(
        r"(?im)^\s*(references|bibliography|acknowledgements?|"
        r"author contributions|conflict of interest|"
        r"funding|appendix|literature review|"
        r"methodology|implementation|results and discussion|"
        r"conclusions?|experimental setup)\s*$",
        "",
        cleaned_text
    )

    # Remove section headings accidentally merged with sentence text.
    cleaned_text = re.sub(
        r"\b(?:abstract|introduction|literature review|"
        r"related work|methodology|materials and methods|"
        r"experimental setup|implementation|results|"
        r"discussion|conclusion|future work)"
        r"\s+(?=[A-Z])",
        "",
        cleaned_text,
        flags=re.IGNORECASE
    )

    # Normalize whitespace.
    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)
    cleaned_text = re.sub(r"\n+", " ", cleaned_text)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

    # Split at punctuation followed by whitespace OR an immediately
    # adjacent capital letter. The second case handles OCR/PDF text such
    # as "... [6].In the study...".
    # Protect common abbreviations before sentence splitting.
    protected_text = re.sub(
        r"\b(et al|e\.g|i\.e|vs|fig|no|vol|dr|mr|mrs)\.",
        lambda match: match.group(0).replace(".", "<DOT>"),
        cleaned_text,
        flags=re.IGNORECASE
    )

    sentences = re.split(
        r'(?<=[.!?])\s+(?=["\'(\[]?[A-Z0-9])'
        r'|(?<=[.!?])(?=[A-Z])',
        protected_text
    )

    # Restore the protected abbreviation periods.
    sentences = [
        sentence.replace("<DOT>", ".")
        for sentence in sentences
    ]

    candidates = []

    current_section_origin = "unclear"

    excluded_patterns = [
        r"\bissn\b",
        r"\bisbn\b",
        r"\bdoi\s*:",
        r"\bavailable online\b",
        r"\bvolume\s+\d+\b",
        r"\bdepartment of\b",
        r"\buniversity of\b",
        r"\bcorresponding author\b",
        r"\ball rights reserved\b",
        r"\bdownloaded from\b",
        r"\bwww\.",
        r"\bhttps?://",
        r"\bkeywords\s*:",
        r"\bcontents\s*:",
        r"\bfigure\s+\d+\b",
        r"\btable\s+\d+\b",
        r"\backnowledg(?:e)?ments?\b",
        r"\bconflict of interest\b",
        r"\bauthor contributions\b",
    ]

    # Common OCR fragments and incomplete-word patterns.
    common_short_words = {
        "a", "an", "as", "at", "be", "by", "do", "for",
        "he", "if", "in", "is", "it", "me", "my", "no",
        "of", "on", "or", "so", "to", "up", "us", "we",
        "the", "and", "but", "can", "not", "are", "was",
        "were", "our", "one", "two", "use", "per",
    }

    for sentence in sentences:

        sentence = sentence.strip()

        # Update the current section when a heading marker appears.
        if "SECTION_CONTEXT_" in sentence:

            if "SECTION_CONTEXT_CURRENT_STUDY" in sentence:
                current_section_origin = "current_study"

            elif "SECTION_CONTEXT_PREVIOUS_STUDY" in sentence:
                current_section_origin = "previous_study"

            sentence = re.sub(
                r"SECTION_CONTEXT_(?:CURRENT|PREVIOUS)_STUDY",
                "",
                sentence
            ).strip()

        if not sentence:
            continue

        validation_text = sentence.lstrip("\"'([{ ")

        # Require complete sentences.
        if not re.search(r'[.!?]["\')\]]*$', sentence):
            continue

        # Require a normal capitalized beginning.
        if not re.match(r"[A-Z]", validation_text):
            continue

        # Reject headings and keyword-like fragments.
        if re.match(
            r"(?i)^(keywords?|abstract|introduction|"
            r"literature review|methodology|implementation|"
            r"results and discussion|conclusion|references)\s*[:.]",
            validation_text
        ):
            continue

        # Restrict sentence length.
        if not 45 <= len(sentence) <= 400:
            continue

        words = re.findall(r"\b[\w'-]+\b", sentence)

        if len(words) < 8:
            continue

        # Reject excessive OCR corruption.
        alphabetic_chars = sum(char.isalpha() for char in sentence)
        total_chars = sum(not char.isspace() for char in sentence)

        if total_chars == 0:
            continue

        alphabetic_ratio = alphabetic_chars / total_chars

        if alphabetic_ratio < 0.55:
            continue

        # Reject suspiciously malformed tokens.
        tokens = sentence.split()

        malformed_tokens = sum(
            1 for token in tokens
            if (
                len(token) > 25
                or re.search(r"[A-Za-z]{2,}\d{3,}", token)
                or re.search(r"\d{4,}[A-Za-z]{2,}", token)
            )
        )

        if malformed_tokens / max(len(tokens), 1) > 0.15:
            continue

        # Reject sentences containing too many isolated OCR fragments.
        short_fragment_count = sum(
            1 for word in words
            if (
                len(word) <= 2
                and word.isalpha()
                and word.lower() not in common_short_words
            )
        )

        if short_fragment_count / max(len(words), 1) > 0.20:
            continue

                # Reject sentences containing multiple OCR-corrupted fragments.
        # This targets broken words and unrelated text merged together.
        ocr_corruption_patterns = [
            r"\b(?:irrele|failorate|similational|moti)\b",
            r"\b[A-Za-z]{2,}\s+[A-Za-z]{1,3}\s+"
            r"(?:often|resulted|recent|advances|state-of-the-art)\b",
            r"\b(?:Once\)|irrele|failorate)\b",
        ]

        if any(
            re.search(pattern, sentence, re.IGNORECASE)
            for pattern in ocr_corruption_patterns
        ):
            continue

        # Reject sentences with several suspiciously incomplete words.
        suspicious_fragments = re.findall(
            r"\b[A-Za-z]{2,}(?:orate|le|mot)\b",
            sentence
        )

        if len(suspicious_fragments) >= 2:
            continue

        sentence_lower = sentence.lower()

        if any(
            re.search(pattern, sentence_lower)
            for pattern in excluded_patterns
        ):
            continue

        # Reject obvious bibliography-style entries.
        # Do not reject "et al." because it can identify previous studies.
        if re.search(
            r"\b(vol\.|no\.\s*\d|pp\.\s*\d+|"
            r"proceedings of the|journal of the)\b",
            sentence_lower
        ):
            continue

        # Reject obvious bibliography-style titles with no research action.
        if (
            sentence.count(":") >= 1
            and not re.search(
                r"\b(used|employed|implemented|developed|"
                r"proposed|evaluated|conducted|achieved|"
                r"demonstrated|compared)\b",
                sentence_lower
            )
        ):
            continue

        category = classify_evidence_sentence(sentence)

        if category is None:
            continue

        candidates.append({
            "category": category,
            "claim": sentence,
            "evidence_quote": sentence,
            "evidence_origin": classify_evidence_origin(
                sentence,
                current_section_origin
            )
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
                "evidence_origin": fact.get(
                    "evidence_origin",
                    "unclear"
                ),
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
            f"EVIDENCE ORIGIN: {fact.get('evidence_origin', 'unclear').upper()}\n"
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

    def build_fact_paragraph(facts, evidence_origin=None):
        """Build a paragraph from verified facts without duplicates."""

        sentences = []
        used_ids = set()

        for fact in facts:

            if (
                evidence_origin is not None
                and fact.get("evidence_origin", "unclear")
                != evidence_origin
            ):
                continue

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

    methodology_facts = get_facts_by_category(
        "METHODOLOGY"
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

    # Fallback: use all verified methods and approaches. This is
    # domain-independent and does not privilege any particular model,
    # application area or discipline.
    if not selected_approach_facts:
        selected_approach_facts = (
            technical_facts + methodology_facts + supporting_facts
        )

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
            "research methods and analytical or technical approaches: "
            + approach_paragraph
        )

    current_result_paragraph = build_fact_paragraph(
        result_facts,
        "current_study"
    )

    previous_result_paragraph = build_fact_paragraph(
        result_facts,
        "previous_study"
    )

    unclear_result_paragraph = build_fact_paragraph(
        result_facts,
        "unclear"
    )

    if current_result_paragraph:
        relevance_sections.append(
            "Results produced by the current study: "
            + current_result_paragraph
        )

    if previous_result_paragraph:
        relevance_sections.append(
            "Results reported by previously published studies "
            "cited in the current paper: "
            + previous_result_paragraph
        )

    if unclear_result_paragraph:
        relevance_sections.append(
            "Reported results with uncertain study attribution. "
            "These findings should not be treated as verified "
            "experiments of the current paper: "
            + unclear_result_paragraph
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
            "Research Methods and Approaches\n"
            + approach_paragraph
        )

    # Reported results.

    # Results from the current paper.

    if current_result_paragraph:
        summary_sections.append(
            "Results of the Current Study\n"
            + current_result_paragraph
        )

    # Results from previously published studies.

    if previous_result_paragraph:
        summary_sections.append(
            "Results from Previous Studies\n"
            "These findings belong to other publications cited "
            "in the current paper and are not experiments "
            "conducted by the current paper's authors.\n"
            + previous_result_paragraph
        )

    # Results with uncertain attribution.

    if unclear_result_paragraph:
        summary_sections.append(
            "Results with Uncertain Attribution\n"
            "The available evidence does not establish which "
            "study produced these results.\n"
            + unclear_result_paragraph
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

    origin_counts = {
        "current_study": 0,
        "previous_study": 0,
        "unclear": 0
    }

    for fact in extracted_facts:
        origin = fact.get("evidence_origin", "unclear")

        if origin in origin_counts:
            origin_counts[origin] += 1

    evidence_quality_notes.append(
        f"Evidence attribution: "
        f"{origin_counts['current_study']} current-study facts, "
        f"{origin_counts['previous_study']} previous-study facts, "
        f"and {origin_counts['unclear']} facts with unclear origin."
    )

    if origin_counts["unclear"] > 0:
        evidence_quality_notes.append(
            "Some extracted claims have uncertain study attribution. "
            "They are presented separately and should be verified "
            "against the original publications."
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
        "evidence_facts": extracted_facts,
        "sources": evidence
    }
