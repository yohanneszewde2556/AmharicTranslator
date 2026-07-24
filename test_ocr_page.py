"""
Test EasyOCR vs PyMuPDF text extraction on dictionary pages.
"""
import fitz
import os
import easyocr

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"

def test_ocr():
    doc = fitz.open(pdf_path)
    page = doc[19] # Page 20
    
    # 1. Render page to high-res image (300 DPI)
    pix = page.get_pixmap(dpi=300)
    img_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\page_20_test.png"
    pix.save(img_path)
    print(f"Saved page image to {img_path}")
    
    # 2. Run EasyOCR on the image for Amharic + English
    print("Running EasyOCR on page 20 image...")
    reader = easyocr.Reader(['amh', 'en'], gpu=True)
    results = reader.readtext(img_path, detail=0)
    
    print("\n--- EasyOCR Output Sample (First 30 lines) ---")
    for line in results[:30]:
        print(line)

if __name__ == "__main__":
    test_ocr()
