"""
Resume parser for PDF and DOCX files using pypdf and python-docx.
Extracts raw text and passes it to the ExtractorAgent heuristics.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Optional


def extract_text_from_pdf(file_path: str) -> str:
    """Extract raw text from a PDF resume using PyMuPDF (fitz), including embedded hyperlinks."""
    try:
        import fitz
        doc = fitz.open(file_path)
        pages_text = []
        for page in doc:
            # Extract plain text with preserved spacing
            text = page.get_text("text")
            if text:
                pages_text.append(text.strip())
            
            # Extract clickable embedded hyperlinks
            links = page.get_links()
            for link in links:
                if "uri" in link:
                    uri = link["uri"]
                    # Only append if it's not a generic intra-document link
                    if uri.startswith("http"):
                        pages_text.append(f"[Embedded Link: {uri}]")
                        
        return "\n".join(pages_text)
    except Exception as e:
        raise ValueError(f"PDF parsing failed for '{file_path}': {e}")


def extract_text_from_docx(file_path: str) -> str:
    """Extract raw text from a DOCX resume using python-docx."""
    try:
        from docx import Document
        doc = Document(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text.strip())
        return "\n".join(paragraphs)
    except Exception as e:
        raise ValueError(f"DOCX parsing failed for '{file_path}': {e}")


def extract_resume_text(file_path: str) -> str:
    """Dispatch to correct extractor based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext in (".docx", ".doc"):
        return extract_text_from_docx(file_path)
    else:
        raise ValueError(f"Unsupported resume file format: '{ext}'")
