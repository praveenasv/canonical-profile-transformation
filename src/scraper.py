"""
Real-Time Web Scraper Module for Profile URLs
Extracts raw text from GitHub and LinkedIn public profiles to verify and enrich candidate data.
"""
import requests
from bs4 import BeautifulSoup
import re
import time
from typing import Optional, Tuple

# Setup headers to look like a standard browser
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8"
}

def scrape_github_profile(url: str) -> Optional[str]:
    """Scrapes profile and repo stats via GitHub API as per requested logic."""
    try:
        # Extract username from URL (e.g., https://github.com/username)
        username = url.strip('/').split('/')[-1]
        
        user_url = f"https://api.github.com/users/{username}"
        user_data = requests.get(user_url, headers=HEADERS, timeout=10).json()
        
        if "message" in user_data and user_data["message"] == "Not Found":
            return None

        # Logic based on user.py from AvikantSrivastava/GitHub-Profile-Scraper
        data_needed = [
            'name', 'type', 'company', 'blog', 'location', 
            'email', 'public_repos', 'followers', 'bio'
        ]
        
        extracted_text = ["GitHub API Profile Data"]
        for key in data_needed:
            if key in user_data and user_data[key]:
                extracted_text.append(f"{key.title()}: {user_data[key]}")
                
        # Logic based on repo.py for skills and projects
        repos_url = f"https://api.github.com/users/{username}/repos?sort=updated&per_page=6"
        repos_data = requests.get(repos_url, headers=HEADERS, timeout=10).json()
        
        if isinstance(repos_data, list):
            repo_names = [r.get("name") for r in repos_data if r.get("name")]
            langs = list(set([r.get("language") for r in repos_data if r.get("language")]))
            
            if repo_names:
                extracted_text.append(f"Top Repositories: {', '.join(repo_names)}")
            if langs:
                extracted_text.append(f"Programming Languages (Skills): {', '.join(langs)}")
                
        return "\n".join(extracted_text)
    except Exception as e:
        print(f"Failed to scrape GitHub '{url}': {e}")
        return None


def scrape_linkedin_profile(url: str) -> Optional[str]:
    """
    Attempts to scrape public LinkedIn profiles.
    Often blocked by auth-walls, so we rely on meta-tags gracefully.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        soup = BeautifulSoup(response.content, "html.parser")
        
        extracted_text = ["LinkedIn Profile Real-Time Scrape Data"]
        
        # Fallback to meta tags which are often served even on auth-wall pages
        title = soup.find("title")
        if title:
            extracted_text.append(f"Title: {title.get_text(strip=True)}")
            
        description = soup.find("meta", {"name": "description"})
        if description and description.get("content"):
            extracted_text.append(f"Description/Summary: {description['content']}")
            
        # If we successfully bypassed the wall, try finding main elements
        experience_sections = soup.find_all("section", {"id": "experience-section"})
        if experience_sections:
            extracted_text.append("Experience section found.")
            for exp in experience_sections:
                extracted_text.append(exp.get_text(separator=" | ", strip=True))
                
        # Skills
        skills_sections = soup.find_all("span", {"class": "pv-skill-category-entity__name-text"})
        if skills_sections:
            skills = [s.get_text(strip=True) for s in skills_sections]
            extracted_text.append(f"Skills: {', '.join(skills)}")
            
        return "\n".join(extracted_text)
    except Exception as e:
        print(f"Failed to scrape LinkedIn '{url}': {e}")
        return None

def fetch_realtime_profile_data(url: str) -> Tuple[Optional[str], str]:
    """
    Identifies the URL type and executes the appropriate scraper.
    Returns (Extracted Text, Source Type).
    """
    url_lower = url.lower()
    if "github.com" in url_lower:
        return scrape_github_profile(url), "github_scraper"
    elif "linkedin.com" in url_lower:
        # Rate limit protection for LinkedIn
        time.sleep(1)
        return scrape_linkedin_profile(url), "linkedin_scraper"
    
    return None, "unknown_scraper"
