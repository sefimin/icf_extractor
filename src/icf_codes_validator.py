import json
from typing import Any, Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from src.llm_client import OpenAIClient
from src.models import ValidationOutput, ValidationResult

def validate_candidates(
    original_hebrew: str,
    english_query: str,
    candidate_list: List[Dict[str, Any]],
) -> List[ValidationResult]:
    """
    Validates candidates against the specific English Query, using Hebrew as evidence.
    """
    if not candidate_list:
        return []

    # 1. Format Candidates (Exact User Format)
    candidates_formatted = "\n\n".join([
        f"ID: {c['ICF Code']}\n"
        f"Title: {c['Title']}\n"
        f"Hierarchy: {c.get('Context', 'N/A')}\n"
        f"Definition: {c.get('Detailed Notes', '')}"
        for c in candidate_list
    ])

    # 2. Define the ONE-SHOT Example
    # Includes: Parent (d450), Distractor (d4552), Specific Child (d4501), Irrelevant Sibling (d4500)
    
    example_input = """
    TARGET CONCEPT (Query): Difficulty walking long distances
    CONTEXT (Hebrew): "המטופל מתהלך עצמאית בבית, אך מתקשה מאוד בהליכה למרחקים ארוכים מחוץ לבית."
    
    CANDIDATES:
    ID: d450
    Title: Walking
    Hierarchy: Activities and participation > Mobility > Walking and moving
    Definition: Moving along a surface on foot, step by step, so that one foot is always on the ground.
    
    ID: d4552
    Title: Running
    Hierarchy: Activities and participation > Mobility > Walking and moving > Moving around
    Definition: Moving with quick steps so that both feet may be simultaneously off the ground.
    
    ID: d4501
    Title: Walking long distances
    Hierarchy: Activities and participation > Mobility > Walking and moving > Walking
    Definition: Walking for more than a kilometre, such as across a village or town.
    
    ID: d4500
    Title: Walking short distances
    Hierarchy: Activities and participation > Mobility > Walking and moving > Walking
    Definition: Walking for less than a kilometre, such as walking around rooms or hallways.

    ID: d6403
    Title: Using household appliances
    Hierarchy: Activities and participation > Domestic life > Household tasks > Doing housework
    Definition: Using all kinds of household appliances, such as washing machines, driers, irons, vacuum cleaners and dishwashers.
    """
    
    example_output = json.dumps({
        "selections": [
            {
                "code": "d450", 
                "title": "Walking",
                "reasoning": "Relevant Parent Code. The patient has a defect in the general category of walking.",
                "is_relevant": True
            },
            {
                "code": "d4552", 
                "title": "Running",
                "reasoning": "Irrelevant. The text does not mention running, nor is it the target concept.",
                "is_relevant": False
            },
            {
                "code": "d4501", 
                "title": "Walking long distances",
                "reasoning": "Exact Match. The text explicitly states difficulty with 'long distances' (מרחקים ארוכים).",
                "is_relevant": True
            },
            {
                "code": "d6403", 
                "title": "Walking short distances",
                "reasoning": "Not relevant to the query. Although the Hebrew context is talking about patient being independent at home (short distances), the query is only about difficulty with long distances.",
                "is_relevant": False
            },
            {
                "code": "d4500", 
                "title": "Using household appliances",
                "reasoning": "Even though it can be implied that the patient uses household appliances, it is not written explicitly. So this is NOT a relevant code.",
                "is_relevant": False
            }
        ]
    })

    # 3. Build the Prompt
    system_text = """You are a strict QA Validator for Medical Coding.
    
    YOUR GOAL: 
    Filter the list of Candidate Codes. Select ONLY those that form a perfect "Triangle of Match":
    1. **Query Match:** The Code Definition matches the English Target Concept.
    2. **Evidence Match:** The Hebrew Text (the context) explicitly supports this concept.
    3. **Scope Match:** The Code is not more specific than the Evidence.
    
    Be very strict and literal in your judgements. Ignore codes that are not EXACTLY described by the query in this specific context.

    --- RULES ---
    1. THINK FIRST: You must explain your reasoning *before* deciding True/False.
    2. STRICT RELEVANCE: The Code's definition must match the **Target Concept** (English Query), as it is interepeted using the context (in Hebrew).
    3. HIERARCHY: Keep both relevant Parents and relevant Children.
    4. NEGATIVE LOGIC:
        - **REJECT HALLUCINATIONS:** If the code implies details (e.g., "Walking on ice", "Pain in hand") that are NOT in the Hebrew text, REJECT it.
        - **REJECT WRONG FOCUS:** If Query is "Pain" (Function) and Candidate is "Leg" (Anatomy/Structure), REJECT the Structure.
        - **REJECT OVER-SPECIFICITY:** If the text says "Difficulty Moving" (General), reject "Difficulty Moving Hand" (Specific) unless the hand is explicitly mentioned as the cause.
        - **REJECT GENERIC STATUS:** If the Hebrew context is a generic status update (e.g., "במגמת שיפור", "משתפר", "מצבו יציב") without a specific function/activity/participation/environmental factor, REJECT all codes.
        - **NO INFERENCE:** Do not infer health-management activities (e.g., diet, fitness, self-care) from generic improvement statements. Only accept if explicitly stated in Hebrew.
    """

    # Combine into template
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("human", "{example_input}"),
        ("ai", "{example_output}"),
        ("human", "TARGET CONCEPT (Query): {query}\nCONTEXT (Hebrew): \"{hebrew}\"\n\nCANDIDATES:\n{candidates}\n\nSelect relevant codes:")
    ])

    # 4. Execute
    llm = OpenAIClient().get_llm(temperature=0)
    chain = prompt | llm.with_structured_output(ValidationOutput)
    
    try:
        response = chain.invoke({
            "example_input": example_input,
            "example_output": example_output,
            "query": english_query,
            "hebrew": original_hebrew,
            "candidates": candidates_formatted
        })
        # Return only the relevant ones
        return [s for s in response.selections if s.is_relevant]
    except Exception as e:
        print(f"Validation Error: {e}")
        return []

def validate_candidates_for_patient(
    patient_candidates_md: List[Dict[str, Any]],
    max_values: Optional[int] = None,
) -> List[List[ValidationResult]]:
    """Validate candidate lists for a single patient."""
    patient_validated_codes = []

    # If max_values is None, use the full length of the dataframe
    # Otherwise, use the provided number
    limit = len(patient_candidates_md) if (max_values is None) else min(len(patient_candidates_md), max_values)

    # Iterate over the generated queries for the specified patient
    for cand in patient_candidates_md[:limit]:
        val_codes = validate_candidates(cand['hebrew_context'], cand['english_query'], cand['candidates'])
        patient_validated_codes.append(val_codes)

    return patient_validated_codes


def dedupe_validated_codes(validated_results_per_query: List[List[ValidationResult]]) -> Dict[str, str]:
    """Deduplicate validated results by code and return code->title map."""
    # Take all validated codes, deduplicate by code, output a list of codes and titles
    unique_codes_dict = {}
    
    for validation_result_list in validated_results_per_query:
        for vr in validation_result_list:
            if vr.code not in unique_codes_dict:
                unique_codes_dict[vr.code] = vr.title

    # unique_codes = list(set(unique_codes_dict.keys()))
    return unique_codes_dict
