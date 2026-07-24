"""
Test Tesseract OCR with amh+eng on page image.
"""
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import os

tesseract_exe = r"C:\Users\User\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = tesseract_exe

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"

def test_ocr_page():
    doc = fitz.open(pdf_path)
    page = doc[18] # Page 19
    
    # Render page to high-res 300 DPI image
    pix = page.get_pixmap(dpi=300)
    img_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\page_19_ocr_test.png"
    pix.save(img_path)
    
    # Run Tesseract OCR with amh+eng
    print("Running Tesseract OCR (amh+eng) on Page 19...")
    img = Image.open(img_path)
    ocr_text = pytesseract.image_to_string(img, lang="amh+eng")
    
    print("\n==================== OCR OUTPUT SAMPLE ====================")
    print(ocr_text[:1200])

if __name__ == "__main__":
    test_ocr_page()
