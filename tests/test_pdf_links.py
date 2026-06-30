import fitz
import os

def create_test_pdf():
    doc = fitz.open()
    page = doc.new_page()
    
    # Write plain text
    page.insert_text((50, 50), "Kathirvel Subramanian", fontsize=16)
    page.insert_text((50, 80), "Check out my GitHub", fontsize=12)
    
    # Create an embedded link over the word "GitHub"
    rect = fitz.Rect(50, 70, 150, 90)
    page.insert_link({"kind": fitz.LINK_URI, "from": rect, "uri": "https://github.com/kathirvel_test_link"})
    
    doc.save("tests/test_resume.pdf")

if __name__ == "__main__":
    create_test_pdf()
