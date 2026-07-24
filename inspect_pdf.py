"""
Inspect Amharic_English_Dictionary.pdf layout and text availability.
"""
import fitz  # PyMuPDF
import os

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"

def inspect():
    doc = fitz.open(pdf_path)
    print(f"Total Pages in PDF: {len(doc)}")
    
    text_found = False
    for i in range(min(5, len(doc))):
        page = doc[i]
        text = page.get_text("text")
        print(f"--- Page {i+1} Text Length: {len(text)} ---")
        if len(text.strip()) > 50:
            print(f"Sample Page {i+1}:\n{text[:500]}\n")
            text_found = True
            
    if not text_found:
        print("PDF appears to be scanned images! OCR (EasyOCR / PyMuPDF OCR) required.")

if __name__ == "__main__":
    inspect()
