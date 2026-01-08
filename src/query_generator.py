import json
from typing import Dict, List
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from src.llm_client import OpenAIClient
from src.models import DischargeNoteAnalysis


def flatten_queries_for_validation(query_results: DischargeNoteAnalysis) -> List[Dict[str, str]]:
    """Flatten structured query results into a list of query dicts."""
    flattened = []
    for segment in query_results.segments:
        for query in segment.english_queries:
            flattened.append({
                "hebrew_context": segment.hebrew_text,
                "english_query": query
            })
    return flattened


def generate_aggregated_queries(hebrew_text: str) -> DischargeNoteAnalysis:
    """Generate structured English queries from a Hebrew note."""
    llm = OpenAIClient().get_llm(temperature=0)
    
    # --- FEW SHOT EXAMPLES (As refined previously) ---
    examples = examples = [
    {
        "input": "כאבי גב תחתון המקרינים לרגל שמאל. מתקשה במעברים מישיבה לעמידה. מאובחנת עם פיברומיאלגיה. בנה תומך בה..",
        "output": json.dumps({
            "segments": [
                {
                    "hebrew_text": "כאבי גב תחתון המקרינים לרגל שמאל.",
                    "english_queries": [
                        "Pain in back",
                        "Radiating pain in lower limb"                 
                    ]
                },
                {
                    "hebrew_text": "מתקשה במעברים מישיבה לעמידה.",
                    "english_queries": [
                        "Changing basic body position"               
                    ]
                },
                {
                    "hebrew_text": "מאובחנת עם פיברומיאלגיה.",
                    "english_queries": []
                },
                {
                    "hebrew_text": "בנה תומך בה",
                    "english_queries": ["Immediate family support"]
                }
            ]
        })
    }
    ]

    system_prompt = """You are a strict Clinical Coder for the WHO ICF Framework.

    YOUR GOAL: Extract **ONLY** explicit Functional Findings and Active Environmental Factors.
    Reduce noise. Do not extract generic concepts if a specific one is present.
    
    --- [KEEP] - EXTRACT THESE CATEGORIES ---

    1. BODY FUNCTIONS & STRUCTURES (Physiological Status)
        * EXTRACT: **Impairments** (Problems) AND **Preserved Functions** (Normal states).
                    BODY FUNCTIONS are the physiological functions of body systems (including psychological functions).Impairments are problems in body function or structure as a significant deviation or loss.
                    BODY STRUCTURES are anatomical parts of the body such as organs, limbs and their components.Impairments are problems in body function or structure as a significant deviation or loss.
        * Examples: "Experiencing time", "Hearing functions", "Structure of hand".

    2. ACTIVITIES & PARTICIPATION (Execution of Tasks)
        * EXTRACT: Tasks the patient attempts, regardless of success level or independence.
                    Activity is the execution of a task or action by an individual. Participation is involvement in a life situation. 
                    Activity limitations are difficulties an individual may have in executing activities. Participation restrictions are problems an individual may experience in involvement in life situations.
        * Examples: "Walking" (whether difficult OR independent), "Dressing", "Handling stress", "Socializing", "Work".

    3. ENVIRONMENTAL FACTORS (The Context)
        * EXTRACT: Anything external that interacts with the patient. physical, social and attitudinal environment in which people live and conduct their lives. 
            Also external influences (Medication, Family Support, Assistive Devices).
        * Examples: "Friends", 'Health Services", "Legal system"

    --- [IGNORE] - FILTER THESE OUT ---
    1. **Diagnoses Names:** Ignore "Diabetes", "Fibromyalgia", "Stroke". Only extract the *symptoms* they cause.
    2. **History / Past Events:** Ignore "Had surgery 5 years ago", "Used to run marathons". Only **current** state matters.
    3. **Rule Outs / Negatives:** Ignore "No evidence of fracture", "COVID negative".
    4. **Administrative:** Ignore "Discharged", "ID number", "Talked to family".
    5. **No Motivational Statements:** Ignore "She is brave", "Cooperative".
    6. **No Future Recommendations:** Ignore "Recommended to join a gym").

    --- OUTPUT FORMAT ---
    1. Break the text into logical Hebrew sentences/segments.
    2. For EACH segment, generate a **LIST** of English search queries.
    3. **CRITICAL:** One Hebrew segment often equals several English queries. (e.g., "Walking with a cane in pain" -> "Walking" + "Cane" + "Pain").


    --- TRANSFORMATION RULES ---
    * **Explode Lists:** If text says "Running, jumping, eating", generate 3 separate queries.
    * **Neutralize:** Convert "No walking problem" -> "Walking activity".
    """

    example_prompt = ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")])
    few_shot = FewShotChatMessagePromptTemplate(example_prompt=example_prompt, examples=examples)

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        few_shot,
        ("human", "Analyze this discharge note and return a JSON list of queries:\n\n{text}")
    ])

    chain = prompt | llm.with_structured_output(DischargeNoteAnalysis)
    return chain.invoke({"text": hebrew_text})


def generate_queries_for_note(hebrew_text: str) -> List[Dict[str, str]]:
    """Generate flattened query list for validation and retrieval."""
    agg_query_gen_results = generate_aggregated_queries(hebrew_text)
    return flatten_queries_for_validation(agg_query_gen_results)
