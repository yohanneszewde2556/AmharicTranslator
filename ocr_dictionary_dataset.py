"""
Automated Tesseract OCR Extraction Pipeline for Leslau Amharic-English Dictionary.

Renders PDF pages to 300 DPI images, applies Tesseract amh+eng OCR, parses English-Amharic
parallel sentence pairs, cleans Ge'ez word separators, and outputs dictionary_clean_ocr.csv.
"""

import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import re
import pandas as pd
import os
import concurrent.futures
from typing import List, Dict

# Configure Tesseract path
TESSERACT_EXE = r"C:\Users\User\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE

PDF_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"
OUTPUT_CSV = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean_ocr.csv"

def clean_ocr_amharic(text: str) -> str:
    """
    Cleans OCR Ge'ez text by standardizing word separators (፤, ፡, ::, +) into spaces
    and stripping trailing dictionary entry headword noise.
    """
    if not text:
        return ""
    # Standardize traditional Ge'ez separators to space
    text = re.sub(r'[፤፡\+•::]', ' ', text)
    
    # Strip trailing inline English headwords / bullet numbers that bled into the line
    # e.g., "መጽሐፉ ረዥም ስለነበረ ማሳጠር ነበረበት abridged (adj.) ያጠረ" -> "መጽሐፉ ረዥም ስለነበረ ማሳጠር ነበረበት"
    text = re.sub(r'\s+[a-zA-Z0-9\s,\'\"\-\(\)]+$', '', text)
    
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def parse_ocr_text_into_pairs(ocr_text: str, page_num: int) -> List[Dict]:
    """
    Parses Tesseract OCR output lines into structured Amharic-English sentence pairs.
    """
    lines = [l.strip() for l in ocr_text.split("\n") if l.strip()]
    pairs = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Match English sentence (Starts with Uppercase or bullet, contains English words, ends with punctuation)
        eng_match = re.match(r'^(?:[*•\d+\.\s]*)?([A-Z][a-zA-Z0-9\s,\'\"\-\(\)\/\?\!]+\.[?!]?)$', line)
        
        if eng_match:
            eng_sentence = eng_match.group(1).strip()
            
            # Look ahead for Amharic translation line
            amh_lines = []
            j = i + 1
            while j < len(lines) and j < i + 4:
                nxt = lines[j]
                # Stop if next line is another English sentence
                if re.match(r'^(?:[*•\d+\.\s]*)?[A-Z][a-zA-Z0-9\s,\'\"\-\(\)\/\?\!]+\.[?!]?$', nxt):
                    break
                # Only include lines containing Ge'ez script (U+1200 - U+137F)
                if re.search(r'[\u1200-\u137F]', nxt):
                    amh_lines.append(nxt)
                j += 1
            
            if amh_lines:
                raw_amh = " ".join(amh_lines).strip()
                clean_amh = clean_ocr_amharic(raw_amh)
                
                # Verify valid English length > 5 and Amharic Ge'ez script present
                if len(eng_sentence) > 5 and re.search(r'[\u1200-\u137F]', clean_amh):
                    pairs.append({
                        "amharic": clean_amh,
                        "english": eng_sentence,
                        "page": page_num
                    })
            i = j - 1
        i += 1
        
    return pairs

def process_page(args) -> List[Dict]:
    doc_path, page_idx = args
    doc = fitz.open(doc_path)
    page = doc[page_idx]
    
    # Render to 300 DPI image in RAM
    pix = page.get_pixmap(dpi=300)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    
    # Run Tesseract OCR (amh+eng)
    ocr_text = pytesseract.image_to_string(img, lang="amh+eng")
    return parse_ocr_text_into_pairs(ocr_text, page_idx + 1)

def run_ocr_pipeline(start_page: int = 14, max_pages: int = 1500):
    print("=" * 65)
    print(f"Amharic PDF Dictionary Tesseract OCR Engine (Pages {start_page+1} to {start_page+max_pages})")
    print("=" * 65)
    
    doc = fitz.open(PDF_PATH)
    end_page = min(start_page + max_pages, len(doc))
    
    page_tasks = [(PDF_PATH, p) for p in range(start_page, end_page)]
    
    all_pairs = []
    # Use 8 parallel worker threads for fast multi-core CPU rendering & OCR
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(process_page, task) for task in page_tasks]
        for idx, future in enumerate(concurrent.futures.as_completed(futures)):
            try:
                pairs = future.result()
                all_pairs.extend(pairs)
            except Exception as e:
                pass

            if (idx + 1) % 20 == 0 or (idx + 1) == len(page_tasks):
                print(f"  Processed [{idx+1:>4}/{len(page_tasks)}] pages... Collected {len(all_pairs)} parallel pairs")
                # Progressively save to CSV so results update live on disk!
                df_temp = pd.DataFrame(all_pairs)
                os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
                df_temp.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(all_pairs)
    print(f"\nTotal Extracted Clean OCR Pairs: {len(df):,}")
    
    if not df.empty:
        os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
        print(f"Saved OCR parallel CSV to: {OUTPUT_CSV}")
        print("\nSample Extracted OCR Pairs:")
        print(df.head(10)[['english', 'amharic']])

if __name__ == "__main__":
    run_ocr_pipeline(start_page=14, max_pages=1500)
 # Batch 1: first 50 pages test
