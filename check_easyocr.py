"""
Check supported language codes in EasyOCR.
"""
import easyocr

print("EasyOCR Supported Languages:")
reader = easyocr.Reader(['en'], gpu=False)
print("EasyOCR module loaded successfully!")
