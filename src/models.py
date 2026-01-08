from pydantic import BaseModel, Field
from typing import List, Optional

# 1. Extraction (Hebrew -> English)
class SentenceExtraction(BaseModel):
    hebrew_text: str = Field(description="The exact original Hebrew sentence or clause (copy-paste).")
    english_queries: List[str] = Field(description="List of distinct, neutral ICF search queries derived from this specific sentence.")

# The Container
class DischargeNoteAnalysis(BaseModel):
    segments: List[SentenceExtraction]

class ValidationResult(BaseModel):
    code: str = Field(description="The alphanumeric ICF code")
    title: str = Field(description="The title of the code")
    # Reasoning FIRST, then final verdict
    reasoning: str = Field(description="Step-by-step logic. Does the query (in the context) explicitly support this code? Why?")
    is_relevant: bool = Field(description="Final verdict: True ONLY if the reasoning confirms a strict match.")
    
class ValidationOutput(BaseModel):
    selections: List[ValidationResult]
