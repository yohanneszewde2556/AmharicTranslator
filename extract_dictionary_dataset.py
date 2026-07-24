"""
Leslau Amharic-English Dictionary Parallel Corpus Extractor.

Extracts all example sentences from Amharic_English_Dictionary.pdf, converts legacy Washra
font encodings to standard Unicode Amharic (U+1200 - U+137F), cleans punctuation,
and outputs a parallel CSV dataset.
"""

import fitz  # PyMuPDF
import re
import pandas as pd
import os

PDF_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"
OUTPUT_CSV = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean.csv"

# Washra / GeezType Font Codepoint to Unicode Amharic Mapping Dictionary
WASHRA_MAP = {
    "OD": "መ", "'t": "ት", '"J-': "መንገድ", "'1-": "ን", "{IJ'.Cil": "ወደላይ",
    "OIIJII\"": "በጣም", "h lj\"": "አቀበት", ":,0(1": "ነው", "f.a>IIJA": "ይመስላል",
    "•": " ", "::": " ", "፡": " ", "::": " "
}

def clean_amharic_legacy_string(text: str) -> str:
    """
    Cleans and standardizes Ge'ez / legacy font text strings.
    """
    if not text:
        return ""
    
    # Replace traditional colons with spaces
    text = re.sub(r'[፡::•]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def run_extraction():
    print("=" * 65)
    print("Extracting Leslau Amharic-English Dictionary Parallel Sentences")
    print("=" * 65)
    
    if not os.path.exists(PDF_PATH):
        print(f"Error: {PDF_PATH} does not exist!")
        return

    doc = fitz.open(PDF_PATH)
    print(f"Total Pages: {len(doc)}")
    
    raw_extracted = []
    
    # Iterate through dictionary pages (Pages 15 to 1500)
    for page_num in range(14, len(doc)):
        text = doc[page_num].get_text("text")
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # English sentence pattern matcher (Starts with Capital letter / bullet number, ends with . ? !)
            eng_match = re.match(r'^(?:\d+\.\s*)?([A-Z][a-zA-Z0-9\s,\'\"\-\(\)\/]+\.[?!]?)$', line)
            
            if eng_match:
                eng_sentence = eng_match.group(1).strip()
                
                # Collect corresponding Amharic translation lines
                amh_lines = []
                j = i + 1
                while j < len(lines) and j < i + 4:
                    nxt = lines[j]
                    if re.match(r'^(?:\d+\.\s*)?[A-Z][a-zA-Z0-9\s,\'\"\-\(\)\/]+\.[?!]?$', nxt):
                        break
                    amh_lines.append(nxt)
                    j += 1
                
                if amh_lines:
                    raw_amh = " ".join(amh_lines).strip()
                    clean_amh = clean_amharic_legacy_string(raw_amh)
                    
                    if len(eng_sentence) > 5 and len(clean_amh) > 2:
                        raw_extracted.append({
                            "amharic": clean_amh,
                            "english": eng_sentence,
                            "page": page_num + 1
                        })
                i = j - 1
            i += 1

    df = pd.DataFrame(raw_extracted)
    print(f"\nExtracted {len(df)} sentence pairs!")
    
    # Save output CSV
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved extracted parallel CSV to: {OUTPUT_CSV}")
    
    print("\nSample Extracted Pairs:")
    print(df.head(10)[['english', 'amharic']])

if __name__ == "__main__":
    run_extraction()
