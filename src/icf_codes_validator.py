import json
from langchain_core.prompts import ChatPromptTemplate
from src.config import get_llm
from src.models import ValidationOutput

def validate_candidates(original_hebrew, english_query, candidate_list):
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
    EVIDENCE (Hebrew): "המטופל מתהלך עצמאית בבית, אך מתקשה מאוד בהליכה למרחקים ארוכים מחוץ לבית."
    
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
                "code": "d4500", 
                "title": "Walking short distances",
                "reasoning": "Not relevant to the query. Although the Hebrew context is talking about patient being independent at home (short distances), the query is only about difficulty with long distances.",
                "is_relevant": False
            }
        ]
    })

    # 3. Build the Prompt
    system_text = """You are an expert Clinical Coder for the WHO ICF.
    
    YOUR TASK:
    Determine which Candidate Codes accurately represent the 'Target Concept' (English Query) based on the 'Evidence' (original Hebrew text used as context).
    Be very strict and literal in your judgements. Ignore codes that are not EXACTLY described by the query in the specific context.

    --- RULES ---
    1. THINK FIRST: You must explain your reasoning *before* deciding True/False.
    2. STRICT RELEVANCE: The Code's definition must match the **Target Concept** (English Query).
    3. HIERARCHY: Keep both relevant Parents and relevant Children.
    4. NEGATIVE LOGIC:
       - Reject codes that are NOT mentioned in the text (e.g. Running).
       - Reject codes that are too specific - for example, reject "Walking on different surfaces" if the query is only about "Walking".
       - Reject codes where they are mentioned in the Hebrew context but not in the query. Codes should match the query (target concept) ONLY, Hebrew text is only used for context.
    5. NOISE HANDLING: If target concept does not appear in the Hebrew text at all, or if it's not a relevant concept (noise), reject all candidates (return empty list).
    """

    # Combine into template
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("human", "{example_input}"),
        ("ai", "{example_output}"),
        ("human", "TARGET CONCEPT (Query): {query}\nEVIDENCE (Hebrew): \"{hebrew}\"\n\nCANDIDATES:\n{candidates}\n\nSelect relevant codes:")
    ])

    # 4. Execute
    llm = get_llm(temperature=0)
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