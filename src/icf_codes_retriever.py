from typing import Any, Dict, List, Optional

from langchain_openai import OpenAIEmbeddings
from langchain_classic.chains.query_constructor.base import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_openai import ChatOpenAI
from src.config import API_KEY, VECTOR_DB_PATH, EMBEDDING_MODEL, get_llm
from src.build_index import get_existing_icf_index, build_icf_index 


def get_retriever(k: int = 7) -> SelfQueryRetriever:
    """Return the vector store retriever."""

    vector_db = get_existing_icf_index()
    if vector_db is None:
        build_icf_index()
        vector_db = get_existing_icf_index()
        if vector_db is None:
            raise ValueError("No existing ICF Vector DB found after build attempt.")

    # 1. Describe the Metadata fields to the LLM
    metadata_field_info = [
        AttributeInfo(
            name="chapter",
            description="The high-level ICF category. One of: ['BODY FUNCTIONS', 'BODY STRUCTURES', 'ACTIVITIES AND PARTICIPATION', 'ENVIRONMENTAL FACTORS']",
            type="string",
        ),
        AttributeInfo(
            name="code",
            description="The specific alphanumeric ICF code (e.g. b110, d450). Body Functions codes start with 'b', Body Structures with 's', Activities and Participation with 'd', and Environmental Factors with 'e'.",
            type="string",
        ),
    ]

    # 2. Define the LLM that will write the filters
    llm = get_llm(temperature=0)

    # 3. Create the Retriever
    # This retriever will split a query like "Walking problems in body functions"
    # into:
    #    Query: "Walking problems"
    #    Filter: chapter == "BODY FUNCTIONS"
    retriever = SelfQueryRetriever.from_llm(
        llm,
        vector_db,
        document_contents="Descriptions of ICF disability codes",
        metadata_field_info=metadata_field_info,
        search_kwargs={"k": k}, 
        verbose=True 
    )

    return retriever

def search_candidates(
    retriever: SelfQueryRetriever,
    english_query: str,
    hebrew_context: str,
) -> Dict[str, Any]:
    """Search the ICF vector DB for candidates matching the English query."""
    candidates_dict = {
        "english_query": english_query,
        "hebrew_context": hebrew_context,
        "candidates": [],
    }
    results = retriever.invoke(english_query)
    for doc in results:
        candidates_dict['candidates'].append(doc.metadata)
    return candidates_dict


def search_candidates_for_patient(
    input_df: Any,
    retriever: SelfQueryRetriever,
    patient_index: int,
    max_values: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Searches the ICF Vector DB for candidates matching the English queries for a given patient
    using the patient index in the input dataframe.
    If max_values is provided, limits the number of rows processed to that number."""
    results_md = []
    try:
        patient_generated_queries = input_df['Generated Queries'].values[patient_index]
    except (KeyError, IndexError, TypeError):
        return results_md

    # If max_values is None, use the full length of the dataframe
    # Otherwise, use the provided number
    limit = len(patient_generated_queries) if max_values is None else max_values

    # Iterate over the generated queries for the specified patient
    for q in patient_generated_queries[:limit]:
        # print(f"Querying for: {q['english_query'], q['hebrew_context']}")
        candidates_dict = search_candidates(retriever, q['english_query'], q['hebrew_context'])

        results_md.append(candidates_dict)  
    return results_md
