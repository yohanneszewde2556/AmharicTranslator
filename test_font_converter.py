"""
Inspect legacy font glyph ASCII values in the Leslau PDF.
"""
import fitz

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"

def inspect_chars():
    doc = fitz.open(pdf_path)
    page = doc[18] # Page 19
    text = page.get_text("text")
    
    print("--- Page 19 Raw Text Sample ---")
    print(repr(text[:500]))

if __name__ == "__main__":
    inspect_chars()
