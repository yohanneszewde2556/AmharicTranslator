"""
Check font encoding across PDF pages.
"""
import fitz
import re

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"

def check_fonts():
    doc = fitz.open(pdf_path)
    unicode_pages = 0
    legacy_pages = 0
    
    for i in range(len(doc)):
        text = doc[i].get_text("text")
        has_geez = bool(re.search(r'[\u1200-\u137F]', text))
        if has_geez:
            unicode_pages += 1
        else:
            legacy_pages += 1
            
    print(f"Total Pages: {len(doc)}")
    print(f"Pages with direct Unicode Ge'ez: {unicode_pages}")
    print(f"Pages with Legacy Font Glyphs : {legacy_pages}")

if __name__ == "__main__":
    check_fonts()
