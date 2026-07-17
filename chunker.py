"""
chunker.py — PDF extraction with OCR fallback for legacy Tamil font PDFs

Problem:
  Old Tamil PDFs use fonts like Bamini, TSCII, TAB that map Tamil glyphs
  to wrong Unicode positions. PyMuPDF extracts the raw glyph indices,
  giving garbled output like "¹Fò ÝˆFÅ®" instead of proper Tamil Unicode.

Solution:
  1. Try PyMuPDF text extraction first (fast, works for Unicode PDFs)
  2. Run is_garbled() to detect if the extracted text is corrupted
  3. If garbled → fall back to OCR:
       pdf2image renders each page as a PNG image
       pytesseract reads the image pixels with lang='tam' (Tamil language pack)
       Returns proper Tamil Unicode text

This auto-detection means you don't need to know which type of PDF you have.
"""

import fitz                     # PyMuPDF — fast text extraction for Unicode PDFs
import re
from typing import List

# OCR imports — only needed for legacy font PDFs
# We import inside functions so the app works even if these aren't installed
# (Unicode Tamil PDFs won't trigger the OCR path at all)
try:
    from pdf2image import convert_from_path   # pip install pdf2image
    import pytesseract                        # pip install pytesseract
    from PIL import Image                     # pip install pillow
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


def is_garbled(text: str, garbled_threshold: float = 0.3) -> bool:
    """
    Detect if extracted text is garbled (legacy Tamil font encoding issue).

    How:
    Count what fraction of characters fall in "suspicious" Unicode ranges.
    Legacy Tamil font PDFs map Tamil glyphs to Latin Extended / Latin-1 Supplement
    ranges (U+0080 to U+024F) — characters like ¹, Ý, ˆ, Å, ®, Ü.
    These are not normal Tamil Unicode (U+0B80–U+0BFF).

    If more than `garbled_threshold` fraction of non-space characters are
    in the suspicious range → the text is garbled → trigger OCR.

    Args:
        text              : extracted text from PyMuPDF
        garbled_threshold : fraction above which we consider text garbled (default 30%)
    Returns:
        True if text appears garbled, False if it looks like valid Unicode text
    """
    if not text or len(text.strip()) < 20:
        # Too short to judge — treat as garbled (empty extraction often means image PDF)
        return True

    chars = [c for c in text if not c.isspace()]
    if not chars:
        return True

    # Count characters in the suspicious range:
    # U+0080–U+024F = Latin Extended — not expected in a Tamil document
    # These appear when Bamini/TSCII glyph positions are read as Unicode
    suspicious = sum(
        1 for c in chars
        if '\u0080' <= c <= '\u024F'   # Latin Extended-A, Extended-B, etc.
    )

    fraction = suspicious / len(chars)
    # Example: "¹Fò ÝˆFÅ® Ü„ê‹" has ~60% suspicious chars → garbled
    # Example: "கதை என்ன" has 0% suspicious chars → clean Tamil Unicode

    return fraction > garbled_threshold


def extract_text_with_ocr(pdf_path: str, lang: str = "tam", poppler_path: str = None) -> str:
    """
    OCR fallback: render each PDF page as an image, run Tesseract Tamil OCR.

    Why images work when text extraction fails:
    The PDF renders correctly on screen (the font has correct visual glyphs).
    We take a screenshot of each page (that's what pdf2image does),
    then Tesseract reads the pixels using its Tamil-trained model
    and outputs proper Unicode Tamil text.

    pdf2image.convert_from_path():
        Converts each page to a PIL Image at the given DPI.
        Higher DPI = better OCR accuracy but slower.
        300 DPI is the standard for OCR quality.

    pytesseract.image_to_string():
        Calls the Tesseract binary with the specified language.
        lang="tam" uses Tamil.traineddata (must be installed with Tesseract).
        Returns a plain Unicode string with all recognized text.

    Args:
        pdf_path : path to the PDF file on disk
        lang     : Tesseract language code ("tam" for Tamil)
    Returns:
        Extracted Tamil Unicode text as one string.
    Raises:
        ImportError if pdf2image/pytesseract/pillow not installed
        pytesseract.TesseractNotFoundError if Tesseract binary not in PATH
    """
    if not OCR_AVAILABLE:
        raise ImportError(
            "OCR packages not installed. Run:\n"
            "  pip install pdf2image pytesseract pillow\n"
            "Also install Tesseract with Tamil language data."
        )

    # Convert all PDF pages to PIL Images at 300 DPI
    # dpi=300: standard for OCR — enough detail for Tamil script recognition
    # Returns: List[PIL.Image.Image], one per page
    # poppler_path: explicit path to poppler's bin/ folder
    # Passing it directly avoids Windows PATH issues entirely
    pages = convert_from_path(pdf_path, dpi=300, poppler_path=poppler_path)

    full_text = ""
    for page_num, page_image in enumerate(pages):
        # image_to_string() calls Tesseract binary under the hood
        # lang="tam" → uses Tamil trained model (tam.traineddata)
        # config="--psm 6": Page Segmentation Mode 6 = "Assume a single uniform block of text"
        #   PSM 3 (default) tries to auto-detect layout — less reliable for PDFs
        #   PSM 6 is more stable for full-page Tamil text blocks
        page_text = pytesseract.image_to_string(
            page_image,
            lang=lang,
            config="--psm 6"
        )
        full_text += page_text + "\n"
        # Progress hint (useful for multi-page PDFs — OCR is slow)
        print(f"OCR: page {page_num + 1}/{len(pages)} done")

    return full_text


def extract_text_from_pdf(pdf_path: str, poppler_path: str = None) -> str:
    """
    Smart extraction: try PyMuPDF first, fall back to OCR if garbled.

    Auto-detection flow:
    1. fitz.open() → fast Unicode extraction
    2. is_garbled() → check if output is legacy-font garbage
    3. If garbled → extract_text_with_ocr() → Tesseract Tamil OCR
    4. Return clean Unicode Tamil text either way

    Args:
        pdf_path: path to the PDF file
    Returns:
        Tamil Unicode text (from direct extraction OR from OCR)
    """
    # ── Step 1: Fast extraction attempt ─────────────────────────
    doc = fitz.open(pdf_path)
    raw_text = ""
    for page in doc:
        raw_text += page.get_text()
    doc.close()

    # ── Step 2: Garble detection ─────────────────────────────────
    if is_garbled(raw_text):
        print("⚠️  Garbled text detected (legacy Tamil font). Switching to OCR...")
        # ── Step 3: OCR fallback ─────────────────────────────────
        # This is slower (30–90 seconds for a 10-page PDF) but gives correct Unicode
        raw_text = extract_text_with_ocr(pdf_path, lang="tam", poppler_path=poppler_path)
        print("✅ OCR complete. Tamil Unicode extracted.")
    else:
        print("✅ Unicode extraction successful. No OCR needed.")

    return raw_text


def clean_text(text: str) -> str:
    """
    Clean extracted text — same logic as before.
    Collapse multiple newlines and spaces from OCR noise.

    OCR output often has more noise than direct extraction:
    extra spaces, stray characters, inconsistent line breaks.
    This normalizes it before chunking.
    """
    text = re.sub(r'\n+', '\n', text)   # multiple newlines → one
    text = re.sub(r' +', ' ', text)     # multiple spaces → one
    return text.strip()


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """
    Split into overlapping word-based chunks.
    Unchanged — works for both Unicode Tamil and English.

    Tamil words are space-separated in Unicode output (same as English),
    so splitting on whitespace works correctly.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += (chunk_size - overlap)

    return chunks