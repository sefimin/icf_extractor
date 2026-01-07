import os
import re
import pandas as pd
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from src.config import VECTOR_DB_PATH, EMBEDDING_MODEL, DATA_DIR, API_KEY, RAG_DB_DIR


def create_rich_text(row):
    # TODO do this step + column renaming before saving the pickl!

    # 1. Start with the Hierarchy Context (Crucial!)
    # Assuming 'Path' is something like "Body Functions > Sensory Functions..."
    text = f"Context: {row.get('Path', '')}\n"

    # 2. Add the Core Identity (from Excel)
    text += f"ICF Code: {row['Code']}\n"
    title = row['Title']
    text += f"Title: {title}\n"

    # 3. Add the PDF Extracted Content
    # This is often where the "gold" keywords are (e.g., specific symptoms)
    if pd.notna(row.get('pdf_text')):
        pdf = row['pdf_text']
        # remove leading title if pdf_text starts with it (allow separators like colon, dash, punctuation or whitespace)
        pattern = r'^\s*' + re.escape(title) + r'(\s*[:\-\u2013\u2014]\s*|\s+)'
        clean_pdf = re.sub(pattern, '', pdf, count=1, flags=re.IGNORECASE)
        if clean_pdf != pdf:
            text = text.replace(pdf, clean_pdf, 1)
        text += f"Detailed Notes:\n{clean_pdf}"
    else:
        text += "Detailed Notes: None\n"
        
    return text


def get_existing_icf_index():
    """Loads an existing ICF Vector DB index if it exists."""
    if os.path.exists(RAG_DB_DIR) and os.path.isdir(RAG_DB_DIR):
        embedding_function = OpenAIEmbeddings(api_key=API_KEY, model=EMBEDDING_MODEL)
        vector_db = Chroma(persist_directory=RAG_DB_DIR, 
                           embedding_function=embedding_function)
        return vector_db
    else:
        print("No existing DB found.")
        return None
    

# Load your prepared definition file (from Notebook 1)
# Assuming you saved the merged definitions to 'merged_defs.pkl'
def build_icf_index():
    embedding_function = OpenAIEmbeddings(api_key=API_KEY, model=EMBEDDING_MODEL)

    # check if the vector DB already exists
    if os.path.exists(RAG_DB_DIR) and os.path.isdir(RAG_DB_DIR):
        print("Found existing DB. Loading without adding duplicates...")
        return get_existing_icf_index()

    # Only run this if the folder doesn't exist!
    print("Loading definitions...")
    # NOTE: make sure you load both the excel codes and the pdf info and save them merged
    df = pd.read_pickle(DATA_DIR / 'merged_defs.pkl')

    df.rename(columns={'Definition': 'pdf_text'}, inplace=True)
    df['rag_content'] = df.apply(create_rich_text, axis=1)
    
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
    vector_db = Chroma.from_documents(docs, embedding_function, persist_directory=RAG_DB_DIR)
    print("Index created successfully!")
    return vector_db

if __name__ == "__main__":
    build_icf_index()