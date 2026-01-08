import pandas as pd
import numpy as np
from pathlib import Path
from typing import List
from pypdf import PdfReader
import re
from src.rag_utils import create_rich_text
from src.config import DATA_DIR


def proccess_merged_dfs_for_indexing(merged_defs: pd.DataFrame) -> pd.DataFrame:
    """Prepare merged definitions for indexing."""
    merged_defs.rename(columns={'Definition': 'pdf_text'}, inplace=True)
    merged_defs['rag_content'] = merged_defs.apply(create_rich_text, axis=1)

    return merged_defs


def enrich_ICF_vocab_with_ICF_manual(
    vocab_df: pd.DataFrame,
    code_definitions_df: pd.DataFrame,
    verbose: bool = False,
) -> pd.DataFrame:
    """Merge extracted ICF code definitions with WHO ICF manual definitions."""
    # Merge extracted definitions with `vocab_df` and report missing descriptions
    # Normalize code keys (remove spaces, lowercase)
    code_definitions_df['Code'] = code_definitions_df['Code'].astype(str).str.replace(r"\s+", "", regex=True).str.lower()

    # Prepare a working copy of vocab_df and normalize its code key as well
    vocab_for_merge = vocab_df.copy()
    vocab_for_merge['Code'] = vocab_for_merge['Code'].astype(str).str.replace(r"\s+", "", regex=True).str.lower()

    # Merge definitions into vocab (left merge keeps vocab rows)
    merged_defs = vocab_for_merge.merge(
        code_definitions_df,
        on='Code',
        how='left'
    )

    # Report counts
    if verbose:
        total = len(merged_defs)
        found = merged_defs['Definition'].notna().sum()
        missing = merged_defs['Definition'].isna().sum()
        print(f"Total vocab rows: {total}")
        print(f"Definitions found: {found}")
        print(f"Missing definitions: {missing}")

        # Show sample missing rows
        if missing:
            cols = ['Code', 'Title', 'Path', 'Definition']
            cols = [c for c in cols if c in merged_defs.columns]
            print('\nSample missing definitions:')
            display(merged_defs.loc[merged_defs['Definition'].isna(), cols].head(50))
        else:
            print('\nNo missing definitions in `vocab_df`.')

        # Also show definitions that were extracted but not present in the vocabulary
        defs_not_in_vocab = set(code_definitions_df['Code']) - set(vocab_for_merge['Code'])
        print(f"\nDefinitions extracted for codes not present in vocabulary: {len(defs_not_in_vocab)}")
        if defs_not_in_vocab:
            print(sorted(list(defs_not_in_vocab))[:50])

    return merged_defs



def join_buffer_text(buffer_text: List[str], join_with: str = "\n") -> str:
    """Join buffer text with a separator."""
    return join_with.join(buffer_text).strip()


def extract_definitions_from_pdf(icf_pdf_file_name: str = "ICF_WHO manual 1.pdf") -> pd.DataFrame:
    """
    Scans the WHO ICF Manual (pages 53-219) for code definitions.
    
    Features:
    1. Normalizes codes (e.g., "b 110" -> "b110") to match Excel.
    2. Extracts full text (Title + Definition + Inclusions/Exclusions).
    3. Skips headers/footers to keep text clean.
    """
    icf_man_path = DATA_DIR / icf_pdf_file_name

    print(f"Reading PDF manual: {icf_man_path}...")
    reader = PdfReader(icf_man_path)
    
    code_definitions = {}
    
    # REGEX EXPLANATION:
    # ^\s* -> Start of line, optional whitespace
    # ([bdse]\s?\d+) -> Capture Group 1: The Code
    #                  Matches 'b', 'd', 's', or 'e', optional space, then digits.
    #                  Examples: "b110", "b 110", "d450", "s730", "e220"
    # \s+           -> Space separator
    # (.+)          -> Capture Group 2: the code description (rest of the line)
    code_pattern = re.compile(r"^\s*([bdse]\s?\d{3,5})\s+(.+)")
    
    # Page Range: 53 to 219 (Indices are 0-based, so 52 to 219)
    # The relevant user manual content starts at page 53.
    start_page = 52 
    end_page = 219
    
    current_code = None
    buffer_text = []

    # Appear at the top of the page when a new high-level class starts
    high_level_class_header = ['BODY FUNCTIONS', 'BODY STRUCTURES', 'ACTIVITIES AND', 'ENVIRONMENTAL']
    
    # We iterate only the relevant pages
    for i in range(start_page, min(end_page, len(reader.pages))):
        page = reader.pages[i]
        text = page.extract_text()
        if not text:
            continue
            
        lines = text.split('\n')
        # Iterate over lines, ignoring the first line which is always a header (TODO make it safer - check content of first row)
        for line in lines[1:]:
            line = line.strip()
            
            # Skip very short lines 
            if len(line) < 3 :
                continue

            # Skip rows with page number
            if line.strip().isdigit():
                continue

            if any(line.startswith(prefix) for prefix in high_level_class_header):
                # 1. Save the previous code if we were working on one
                if current_code and buffer_text:
                    code_definitions[current_code] = join_buffer_text(buffer_text, join_with=' ')
                
                # 2. RESET current_code to None.
                # This ensures that the text following this header (introductory 
                # chapter text) is NOT appended to the previous code.
                current_code = None
                buffer_text = []
                
                # 3. Skip this line so the header name isn't saved anywhere
                continue

            # CHECK: Is this a Code line?
            match = code_pattern.match(line)
            if match:
                # 1. Save Previous Code
                if current_code and buffer_text:
                    full_def = join_buffer_text(buffer_text, join_with=' ')
                    code_definitions[current_code] = full_def
                
                # 2. Extract New Code
                raw_code = match.group(1)
                # Normalize: Remove space (b 110 -> b110)
                current_code = raw_code.replace(" ", "")
                
                # Start new buffer with the Title
                buffer_text = [match.group(2).strip()]
                
            # TODO: Implement extraction for Block headers (e.g. "Chapter 1 Mental functions")
                
            else:
                # 3. Append to Current Code's definition
                # We only append if we are currently tracking a code
                if current_code:
                    buffer_text.append(line)

    # Save the last code found
    if current_code and buffer_text:
        code_definitions[current_code] = join_buffer_text(buffer_text, join_with=' ')
        
    print(f"Extracted definitions for {len(code_definitions)} codes from PDF.")

    code_definitions_df = pd.DataFrame(code_definitions.items(), columns=['Code', 'Definition'])
    return code_definitions_df


def load_ICF_vocab(vocab_file_name: str = "ICF_Code_vocabulary.xlsx") -> pd.DataFrame:
    """
    Parses the hierarchical Excel file into a flat, searchable format.
    """
    vocab_path = DATA_DIR / 'ICF_Code_vocabulary.xlsx'
    # TODO catch try if loading fails
    raw_df = pd.read_excel(vocab_path)
    
    enriched_rows = []
    path_stack = [] 
    
    for _, row in raw_df.iterrows():
        original_title = str(row['Title'])
        code = row['Code']
        
        # 1. CLEAN TITLE & CALCULATE DEPTH
        # lstrip('- ') removes all leading dashes AND spaces
        clean_title = original_title.lstrip('- ').strip()
        
        # logic: The "prefix" is whatever was removed from the left
        prefix_len = len(original_title) - len(original_title.lstrip('- '))
        prefix = original_title[:prefix_len]
        
        # Count ONLY the dashes in that prefix (ignores dashes inside the title)
        depth = prefix.count('-')
        
        # 2. Skip the useless root "ICF Category"
        if clean_title.lower() == "icf category":
            continue
        # If it got to the "ICF Qualifier", stop processing further as there is no additional ICF category information - just qualifiers for each category
        if clean_title.lower() == "icf qualifier":
            break

        # 3. Update the Stack
        # Use depth-1 so siblings are popped off.
        # e.g., If Depth is 3, we want the first 2 parents.
        safe_index = max(0, depth - 1)
        path_stack = path_stack[:safe_index]
        path_stack.append(clean_title)
        
        # 4. Construct Context
        # Parent path is everything in the stack except the current item
        parents = path_stack[:-1]
        path_string = " > ".join(parents)
        
        # 5. Save only if it's likely a target code (has a code ID)
        if pd.notna(code):
            enriched_rows.append({
                'Code': str(code).strip(),
                'Title': clean_title,
                'Path': path_string
            })

    df = pd.DataFrame(enriched_rows)
    return df
