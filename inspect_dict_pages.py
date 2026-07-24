"""
Inspect dictionary content pages in Amharic_English_Dictionary.pdf.
"""
import fitz
import os

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"

def inspect_dict():
    doc = fitz.open(pdf_path)
    print(f"Total Pages: {len(doc)}")
    
    # Inspect pages 15 to 25
    for page_num in range(15, 25):
        text = doc[page_num].get_text("text")
        print(f"==================== PAGE {page_num + 1} ====================")
        print(text[:1000])
        print("...\n")

if __name__ == "__main__":
    inspect_dict()
