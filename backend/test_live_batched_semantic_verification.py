from app.agents import comparative_synthesis_agent as agent


comparison_claims = [
    {
        "name": "TRAINING DATA",
        "claim": "Insufficient training data is a limitation.",
        "evidence_ids": ["E1", "E2"]
    },
    {
        "name": "DATA PRIVACY",
        "claim": "Data privacy and security are significant challenges.",
        "evidence_ids": ["E3", "E4"]
    }
]


evidence_lookup = {
    "E1": {
        "paper_id": 1,
        "paper_title": "Training Study A",
        "category": "limitation",
        "claim": "Insufficient training samples limit model performance.",
        "evidence_quote": "The small size of the training dataset limited the model's ability to recognize several unsafe behaviours.",
        "evidence_origin": "current_study",
        "page_number": 1
    },
    "E2": {
        "paper_id": 2,
        "paper_title": "Training Study B",
        "category": "limitation",
        "claim": "Insufficient training samples cause overfitting.",
        "evidence_quote": "The use of insufficient training samples can lead to overfitting and reduced model accuracy.",
        "evidence_origin": "current_study",
        "page_number": 2
    },
    "E3": {
        "paper_id": 3,
        "paper_title": "Privacy Study",
        "category": "limitation",
        "claim": "Data privacy is a limitation.",
        "evidence_quote": "Ensuring data privacy and security during data sharing and storage remains a significant challenge.",
        "evidence_origin": "current_study",
        "page_number": 3
    },
    "E4": {
        "paper_id": 4,
        "paper_title": "Training Study C",
        "category": "limitation",
        "claim": "Insufficient training data affects accuracy.",
        "evidence_quote": "The limited number of training examples resulted in reduced model accuracy.",
        "evidence_origin": "current_study",
        "page_number": 4
    }
}


for test_case in comparison_claims:

    print("\n" + "=" * 65)
    print("ISOLATED VERIFICATION:", test_case["name"])
    print("=" * 65)

    comparison = {
        field: []
        for field in agent.COMPARISON_FIELDS
    }

    comparison["similarities"] = [
        {
            "claim": test_case["claim"],
            "evidence_ids": test_case["evidence_ids"]
        }
    ]

    result = agent.verify_comparison_evidence(
        comparison,
        evidence_lookup
    )

    print("\nISOLATED TEST SUMMARY")
    print("Test:", test_case["name"])
    print("Verified evidence pairs:", result.get("verified_pairs"))
    print("Rejected evidence pairs:", result.get("rejected_pairs"))

    retained = result["comparison"]["similarities"]

    print("Retained claims:", len(retained))

    for claim in retained:
        print("Retained:", claim)

print("\nISOLATED VERIFICATION EXPERIMENT COMPLETED")
