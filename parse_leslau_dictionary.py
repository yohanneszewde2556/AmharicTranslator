"""
Leslau Dictionary Parser Script.
Parses English sentence - Amharic sentence pairs from Amharic_English_Dictionary.pdf.
"""
import fitz
import re
import pandas as pd
import os

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"
output_csv = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean.csv"

def extract_dictionary_pairs():
    print("=" * 60)
    print("Extracting Leslau Amharic-English Dictionary Parallel Pairs")
    print("=" * 60)
    
    doc = fitz.open(pdf_path)
    print(f"Total Pages in PDF: {len(doc)}")
    
    raw_pairs = []
    
    # Dictionary pages typically span from page 15 to 1500
    for page_idx in range(14, len(doc)):
        text = doc[page_idx].get_text("text")
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # Match English sentence pattern: Starts with uppercase letter or number, ends with period/question mark/exclamation mark
            # e.g., "The whole building was ablaze." or "1. He is an able speaker."
            eng_match = re.match(r'^(?:\d+\.\s*)?([A-Z][a-zA-Z0-9\s,\'\"\-\(\)\/]+\.\s*)$', line)
            
            if eng_match:
                eng_sentence = eng_match.group(1).strip()
                # Look ahead in next 1 to 3 lines for corresponding Amharic text
                amharic_lines = []
                j = i + 1
                while j < len(lines) and j < i + 4:
                    nxt = lines[j]
                    # Stop if we encounter another English sentence or headword
                    if re.match(r'^(?:\d+\.\s*)?[A-Z][a-zA-Z0-9\s,\'\"\-\(\)\/]+\.\s*$', nxt):
                        break
                    # Collect line if it contains Ge'ez script or dictionary punctuation
                    amharic_lines.append(nxt)
                    j += 1
                
                if amharic_lines:
                    amharic_text = " ".join(amharic_lines).strip()
                    # Clean Ge'ez word separator colons (፡) into normal spaces
                    amharic_clean = re.sub(r'፡', ' ', amharic_text)
                    amharic_clean = re.sub(r'\s+', ' ', amharic_clean).strip()
                    
                    if len(eng_sentence) > 5 and len(amharic_clean) > 2:
                        raw_pairs.append({
                            "amharic": amharic_clean,
                            "english": eng_sentence,
                            "page": page_idx + 1
                        })
                i = j - 1
            i += 1

    df = pd.DataFrame(raw_pairs)
    print(f"Successfully extracted {len(df)} candidate parallel sentence pairs!")
    
    if not df.empty:
        print("\nSample Extracted Pairs:")
        print(df.head(10)[['english', 'amharic']])
        
        # Save raw extracted CSV
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"\nSaved clean CSV to: {output_csv}")

if __name__ == "__main__":
    extract_dictionary_pairs()
