import re

import pandas as pd


def create_rich_text(row: pd.Series) -> str:
    """Build the combined RAG text block for a code row."""
    
    # 1. Start with the Hierarchy Context (Crucial!)
    # Assuming 'Path' is something like "Body Functions > Sensory Functions..."
    text = f"Context: {row.get('Path', '')}\n"

    # 2. Add the Core Identity (from Excel)
    text += f"ICF Code: {row['Code']}\n"
    title = row['Title']
    text += f"Title: {title}\n"

    # 3. Add the PDF Extracted Content
    if pd.notna(row.get('pdf_text')):
        pdf = row['pdf_text']
        # remove leading title if pdf_text starts with it (allow separators like colon, dash, punctuation or whitespace)
        pattern = r'^\s*' + re.escape(title) + r'(\s*[:\-\u2013\u2014]\s*|\s+)'
        clean_pdf = re.sub(pattern, '', pdf, count=1, flags=re.IGNORECASE)
        # append the cleaned PDF text directly
        text += f"Detailed Notes:\n{clean_pdf}"
    else:
        text += "Detailed Notes: None\n"
        
    return text
