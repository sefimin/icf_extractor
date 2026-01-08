import os
import re
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from src.config import VECTOR_DB_PATH, EMBEDDING_MODEL, DATA_DIR, API_KEY, RAG_DB_DIR
from src.data_loader import (
    enrich_ICF_vocab_with_ICF_manual,
    extract_definitions_from_pdf,
    load_ICF_vocab,
    proccess_merged_dfs_for_indexing,
)
from src.rag_utils import create_rich_text


ProgressCallback = Callable[[str, int, int], None]


def get_existing_icf_index() -> Optional[Chroma]:
    """Load the existing ICF vector DB index if it exists."""
    if os.path.exists(RAG_DB_DIR) and os.path.isdir(RAG_DB_DIR):
        embedding_function = OpenAIEmbeddings(api_key=API_KEY, model=EMBEDDING_MODEL)
        vector_db = Chroma(persist_directory=RAG_DB_DIR, 
                           embedding_function=embedding_function)
        return vector_db
    else:
        print("No existing DB found.")
        return None
    

def ensure_merged_defs(
    merged_path: Path = DATA_DIR / "merged_defs.pkl",
    vocab_path: Path = DATA_DIR / "ICF_Code_vocabulary.xlsx",
    manual_path: Path = DATA_DIR / "ICF_WHO manual 1.pdf",
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Create merged_defs.pkl from raw sources when missing."""
    if merged_path.exists():
        return merged_path

    missing = [str(p) for p in [vocab_path, manual_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required data files. Please add them to data/: "
            + ", ".join(missing)
        )

    total_steps = 5
    if progress_callback:
        progress_callback("Loading ICF vocabulary...", 1, total_steps)
    vocab_df = load_ICF_vocab()

    if progress_callback:
        progress_callback("Extracting definitions from PDF...", 2, total_steps)
    defs_df = extract_definitions_from_pdf(manual_path.name)

    if progress_callback:
        progress_callback("Merging vocabulary with definitions...", 3, total_steps)
    merged_defs = enrich_ICF_vocab_with_ICF_manual(vocab_df, defs_df, verbose=False)

    if progress_callback:
        progress_callback("Preparing merged definitions...", 4, total_steps)
    merged_defs = proccess_merged_dfs_for_indexing(merged_defs)

    if progress_callback:
        progress_callback("Saving merged_defs.pkl...", 5, total_steps)
    merged_defs.to_pickle(merged_path)
    return merged_path


def build_icf_index(progress_callback: Optional[ProgressCallback] = None) -> Chroma:
    """Build or load the ICF vector DB index."""
    # Load your prepared definition file (from Notebook 1)
    # Assuming you saved the merged definitions to 'merged_defs.pkl'
    embedding_function = OpenAIEmbeddings(api_key=API_KEY, model=EMBEDDING_MODEL)

    # check if the vector DB already exists
    if os.path.exists(RAG_DB_DIR) and os.path.isdir(RAG_DB_DIR):
        print("Found existing DB. Loading without adding duplicates...")
        return get_existing_icf_index() 

    # Only run this if the folder doesn't exist!
    print("Loading definitions...")
    
    merged_path = ensure_merged_defs(progress_callback=progress_callback)
    df = pd.read_pickle(merged_path)
    
    docs = []
    
    for _, row in df.iterrows():
        # 1. The Content (What the AI reads)
        content = row['rag_content']
        
        # 2. The Metadata (What the System filters by)
        meta = {
            "Context": row['Path'],
            "ICF Code": row['Code'],
            "Chapter": row['Path'].split('>')[0].strip(), # e.g., "BODY FUNCTIONS"
            "Title": row['Title'],
            "Detailed Notes": row['pdf_text'] if pd.notna(row['pdf_text']) else ""
        }
        
        doc = Document(page_content=content, metadata=meta)
        docs.append(doc)

    print(f"Indexing {len(docs)} codes...")
    if progress_callback:
        progress_callback("Indexing vector DB...", 1, 1)
    vector_db = Chroma.from_documents(docs, embedding_function, persist_directory=RAG_DB_DIR)
    print("Index created successfully!")
    return vector_db

if __name__ == "__main__":
    build_icf_index()
