import re
from datetime import datetime
from typing import Optional, Dict

# Country mapping for common variations
COUNTRY_MAP: Dict[str, str] = {
    "united states": "US",
    "united states of america": "US",
    "usa": "US",
    "u.s.a.": "US",
    "us": "US",
    "india": "IN",
    "ind": "IN",
    "in": "IN",
    "united kingdom": "GB",
    "uk": "GB",
    "u.k.": "GB",
    "great britain": "GB",
    "gb": "GB",
    "canada": "CA",
    "can": "CA",
    "ca": "CA",
    "germany": "DE",
    "deutschland": "DE",
    "de": "DE",
    "france": "FR",
    "fr": "FR",
    "australia": "AU",
    "aus": "AU",
    "au": "AU",
    "singapore": "SG",
    "sgp": "SG",
    "sg": "SG",
    "netherlands": "NL",
    "nl": "NL",
    "brazil": "BR",
    "brasil": "BR",
    "br": "BR",
    "japan": "JP",
    "jpn": "JP",
    "jp": "JP",
}

MONTH_MAP: Dict[str, str] = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12"
}

def normalize_phone(phone_str: Optional[str]) -> Optional[str]:
    """
    Standardize phone numbers to E.164 format.
    E.164 numbers are prefixed with '+' and followed by country code + subscriber number (up to 15 digits).
    """
    if not phone_str or not isinstance(phone_str, str):
        return None
        
    cleaned = phone_str.strip()
    if not cleaned:
        return None
        
    # Check if it starts with 00 (international prefix) and replace with +
    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
        
    # Extract only + and digits
    digits_only = re.sub(r"[^\d+]", "", cleaned)
    
    # If it is empty
    if not digits_only or digits_only == "+":
        return None
        
    # Handle case where + is present
    if digits_only.startswith("+"):
        # Validate E.164: + followed by 7-15 digits
        digits = digits_only[1:]
        if 7 <= len(digits) <= 15:
            return digits_only
        return None
        
    # If no leading +, handle domestic cases
    # For US: 10 digits without + -> add +1
    if len(digits_only) == 10:
        return f"+1{digits_only}"
    # US with leading 1 but no +
    elif len(digits_only) == 11 and digits_only.startswith("1"):
        return f"+{digits_only}"
    # Other lengths (e.g. India 10 digits but needs +91, since we don't know the default,
    # let's check if it starts with common country codes or just prepend + if it's already got a country prefix,
    # or return it as-is prefixed with + if it's long enough).
    elif 10 < len(digits_only) <= 15:
        return f"+{digits_only}"
        
    return None

def normalize_date(date_str: Optional[str]) -> Optional[str]:
    """
    Convert dates in various formats to YYYY-MM format.
    Returns None for Present/Current/Now.
    """
    if not date_str or not isinstance(date_str, str):
        return None
        
    cleaned = date_str.strip().lower()
    if cleaned in ("present", "current", "now", "ongoing", "active", ""):
        return None
        
    # 1. Check YYYY-MM-DD or YYYY-MM (e.g., 2020-03-12, 2020/03)
    match_yyyy_mm = re.search(r"\b(\d{4})[-/](\d{1,2})\b", cleaned)
    if match_yyyy_mm:
        year = match_yyyy_mm.group(1)
        month = f"{int(match_yyyy_mm.group(2)):02d}"
        return f"{year}-{month}"
        
    # 2. Check Month YYYY or Mon YYYY (e.g. May 2018, Jan 2020, January-2020)
    # Find a 4-digit year first
    match_year = re.search(r"\b(\d{4})\b", cleaned)
    if match_year:
        year = match_year.group(1)
        # Check if any month name is in the string
        for m_name, m_num in MONTH_MAP.items():
            if m_name in cleaned:
                return f"{year}-{m_num}"
        # If year found but no month name, search for MM/YYYY or MM-YYYY
        match_mm_yyyy = re.search(r"\b(\d{1,2})[-/](\d{4})\b", cleaned)
        if match_mm_yyyy:
            month = f"{int(match_mm_yyyy.group(1)):02d}"
            return f"{match_mm_yyyy.group(2)}-{month}"
        # Just YYYY format -> default to YYYY-01
        return f"{year}-01"
        
    # 3. Handle 2-digit years (e.g. '20, '22) with month names
    match_2d_year = re.search(r"\b(?:'|’)?(\d{2})\b", cleaned)
    if match_2d_year:
        year_val = int(match_2d_year.group(1))
        # assume 20xx for < 50, otherwise 19xx
        year = f"20{year_val:02d}" if year_val < 50 else f"19{year_val:02d}"
        for m_name, m_num in MONTH_MAP.items():
            if m_name in cleaned:
                return f"{year}-{m_num}"
                
    return None

def normalize_country(country_str: Optional[str]) -> Optional[str]:
    """
    Standardize country name to ISO-3166 alpha-2 (e.g. "US", "IN").
    """
    if not country_str or not isinstance(country_str, str):
        return None
        
    cleaned = country_str.strip().lower()
    if not cleaned:
        return None
        
    # Direct lookup
    if cleaned in COUNTRY_MAP:
        return COUNTRY_MAP[cleaned]
        
    # Check if already ISO-3166 alpha-2 (2 letters)
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned.upper()
        
    return None
