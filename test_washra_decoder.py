"""
Inspect and decode Washra / Ethiopic legacy font strings.
"""
import fitz

pdf_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\Amharic_English_Dictionary.pdf"

# Washra font character map table
WASHRA_TO_UNICODE = {
    # Vowels & basic consonants
    'a': 'አ', 'u': 'ኡ', 'i': 'ኢ', 'e': 'እ', 'o': 'ኦ',
    'b': 'በ', 'g': 'ገ', 'd': 'ደ', 'h': 'ሀ', 'w': 'ወ', 'z': 'ዘ',
    'm': 'መ', 'n': 'ነ', 's': 'ሰ', 'r': 'ረ', 'l': 'ለ', 'k': 'ከ',
    't': 'ተ', 'p': 'ፐ', 'f': 'ፈ', 'c': 'ቸ', 'j': 'ጀ', 'q': 'ቀ',
    'v': 'ቨ', 'y': 'የ', 'x': 'ሸ', 'S': 'ሠ', 'H': 'ሐ', 'C': 'ጨ',
    'T': 'ጠ', 'P': 'ጰ', 'Z': 'ጸ', 'Q': 'ቈ', 'K': 'ኰ', 'G': 'ጐ'
}

def decode_sample():
    doc = fitz.open(pdf_path)
    page = doc[14] # Page 15
    text = page.get_text("text")
    print("--- Page 15 Text Raw Sample ---")
    print(text[:400])

if __name__ == "__main__":
    decode_sample()
