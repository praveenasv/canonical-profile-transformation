import uuid
from typing import Dict, Any, List

# Source Authority Ranking Weights
SOURCE_AUTHORITY = {
    "github_api": 0.95,
    "linkedin_api": 0.95,
    "github_scraper": 0.95,
    "linkedin_scraper": 0.95,
    "ats_json": 0.85,
    "recruiter_csv": 0.75,
    "resume_docx": 0.60,
    "resume_pdf": 0.60,
    "recruiter_notes": 0.60,
}

# Mapping of file names or contents to their source group
def detect_source_type(file_name: str, content_preview: str = "") -> str:
    lower_name = file_name.lower()
    if lower_name.startswith("scrape:github"):
        return "github_scraper"
    if lower_name.startswith("scrape:linkedin"):
        return "linkedin_scraper"
    
    if lower_name.endswith(".csv"):
        return "recruiter_csv"
    elif lower_name.endswith(".json"):
        if "github" in lower_name:
            return "github_api"
        elif "linkedin" in lower_name:
            return "linkedin_api"
        else:
            return "ats_json"
    elif lower_name.endswith(".txt"):
        return "recruiter_notes"
    elif lower_name.endswith(".pdf"):
        return "resume_pdf"
    elif lower_name.endswith(".docx"):
        return "resume_docx"
    
    # Try basic content matching
    if content_preview:
        if "github" in content_preview.lower():
            return "github_api"
        elif "linkedin" in content_preview.lower():
            return "linkedin_api"
        elif "ats" in content_preview.lower():
            return "ats_json"
            
    return "recruiter_notes" # fallback

def create_empty_canonical_profile() -> Dict[str, Any]:
    """Creates a blank candidate profile with correct defaults matching the canonical schema."""
    return {
        "candidate_id": str(uuid.uuid4()),
        "full_name": "",
        "emails": [],
        "phones": [],
        "location": {
            "city": None,
            "region": None,
            "country": None
        },
        "links": {
            "linkedin": None,
            "github": None,
            "portfolio": None,
            "other": []
        },
        "headline": None,
        "years_experience": None,
        "skills": [],
        "experience": [],
        "education": [],
        "provenance": [],
        "overall_confidence": 0.0
    }
