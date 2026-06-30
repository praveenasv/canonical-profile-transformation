import os
import json
import re
from typing import Dict, Any, List, Tuple, Optional, Literal

# Import LangChain and LangGraph core components
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

from src.schema import create_empty_canonical_profile, SOURCE_AUTHORITY, detect_source_type
from src.normalizer import normalize_phone, normalize_date, normalize_country

# 1. State Definition
class CandidateGraphState(Dict[str, Any]):
    """
    State representation for the candidate ingestion graph.
    Inherits from dict to ensure compatibility with standard python json parsing and LangGraph states.
    """
    inputs_dir: str
    raw_files: List[Dict[str, Any]]
    extracted_profiles: List[Dict[str, Any]]
    fused_profiles: List[Dict[str, Any]]
    critic_feedback: Dict[str, List[str]]
    execution_logs: List[str]
    api_key: str
    model_name: str
    self_correction_attempts: int

# Helpers to invoke LangChain
def call_langchain_gemini(prompt: str, system_instruction: str, api_key: str, model_name: str) -> Optional[str]:
    """Invokes Gemini using LangChain LLM Client."""
    if not api_key:
        return None
    try:
        llm = ChatGoogleGenerativeAI(
            model=model_name or "gemini-1.5-flash",
            google_api_key=api_key,
            temperature=0.0
        )
        messages = [
            SystemMessage(content=system_instruction),
            HumanMessage(content=prompt)
        ]
        response = llm.invoke(messages)
        return str(response.content)
    except Exception as e:
        print(f"[LangChain LLM] API call failed: {e}. Falling back to heuristic engines.", flush=True)
        return None


class ExtractorAgent:
    """Parses unstructured text (resumes, notes) using LangChain."""
    
    COMMON_SKILLS = {
        "python", "javascript", "typescript", "java", "c++", "c#", "go", "golang", "rust", "ruby", "php",
        "react", "angular", "vue", "node", "nodejs", "express", "django", "flask", "spring", "dotnet",
        "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch", "cassandra", "dynamodb",
        "aws", "azure", "gcp", "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins", "git",
        "machine learning", "ml", "artificial intelligence", "ai", "deep learning", "nlp", "data science"
    }

    def run(self, raw_text: str, filename: str, api_key: str = "", model_name: str = "") -> Dict[str, Any]:
        api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
        
        if api_key:
            system_prompt = (
                "You are an expert recruitment Extractor Agent. Your job is to parse unstructured resumes or recruiter notes "
                "and extract talent profile fields matching the target schema. Output raw JSON only. "
                "Do not invent any details. Extract only what is present in the text. "
                "Target JSON schema: "
                "{\n"
                "  \"full_name\": \"string\",\n"
                "  \"emails\": [\"string\"],\n"
                "  \"phones\": [\"string\"],\n"
                "  \"location\": {\"city\": \"string|null\", \"region\": \"string|null\", \"country\": \"string|null\"},\n"
                "  \"links\": {\"linkedin\": \"string|null\", \"github\": \"string|null\", \"portfolio\": \"string|null\", \"other\": [\"string\"]},\n"
                "  \"headline\": \"string|null\",\n"
                "  \"years_experience\": number|null,\n"
                "  \"skills\": [\"string\"],\n"
                "  \"experience\": [{\"company\": \"string\", \"title\": \"string\", \"start\": \"YYYY-MM\", \"end\": \"YYYY-MM|null\", \"summary\": \"string|null\"}],\n"
                "  \"education\": [{\"institution\": \"string\", \"degree\": \"string|null\", \"field\": \"string|null\", \"end_year\": number|null}]\n"
                "}"
            )
            prompt = f"Extract candidate profile information from the following text:\n\n{raw_text}"
            llm_output = call_langchain_gemini(prompt, system_prompt, api_key, model_name)
            if llm_output:
                try:
                    cleaned_json = CriticAgent().clean_and_parse_json(llm_output)
                    if cleaned_json:
                        return self._map_to_canonical(cleaned_json, filename)
                except Exception:
                    pass
                    
        # Heuristic Fallback
        return self._extract_heuristically(raw_text, filename)
        
    def _extract_heuristically(self, text: str, filename: str) -> Dict[str, Any]:
        profile = create_empty_canonical_profile()
        
        # 1. Emails
        emails = list(set(re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)))
        profile["emails"] = [e.lower() for e in emails]
        
        # 2. Phones
        phones = re.findall(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}|\+?\d{10,12}", text)
        normalized_phones = []
        for p in phones:
            norm = normalize_phone(p)
            if norm and norm not in normalized_phones:
                normalized_phones.append(norm)
        profile["phones"] = normalized_phones
        
        # 3. Links
        linkedin = re.search(r"(https?://(?:www\.)?linkedin\.com/in/[a-zA-Z0-9_-]+)", text, re.IGNORECASE)
        if linkedin:
            profile["links"]["linkedin"] = linkedin.group(1)
        github = re.search(r"(https?://(?:www\.)?github\.com/[a-zA-Z0-9_-]+)", text, re.IGNORECASE)
        if github:
            profile["links"]["github"] = github.group(1)
            
        # 4. Name extraction
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        name = ""
        for line in lines[:5]:
            match = re.search(r"^(?:name|candidate)\s*:\s*(.*)$", line, re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                break
        if not name and lines:
            first_line = lines[0]
            if len(first_line.split()) <= 4 and not any(k in first_line.lower() for k in ["resume", "profile", "cv", "notes"]):
                name = first_line
        profile["full_name"] = name
        
        # 5. Skills
        found_skills = []
        for skill in self.COMMON_SKILLS:
            if re.search(r"\b" + re.escape(skill) + r"\b", text.lower()):
                name_fmt = skill.title() if len(skill) > 3 else skill.upper()
                if skill == "c++":
                    name_fmt = "C++"
                elif skill == "c#":
                    name_fmt = "C#"
                elif skill == "nodejs":
                    name_fmt = "Node.js"
                elif skill == "javascript":
                    name_fmt = "JavaScript"
                elif skill == "typescript":
                    name_fmt = "TypeScript"
                found_skills.append({
                    "name": name_fmt,
                    "confidence": SOURCE_AUTHORITY["recruiter_notes"],
                    "sources": [filename]
                })
        profile["skills"] = found_skills
        
        # 6. Experience
        exp_entries = []
        for line in lines:
            match_exp = re.search(r"^(.*?)\s+at\s+(.*?)\s*\((.*?)\)$", line, re.IGNORECASE)
            if match_exp:
                title = match_exp.group(1).strip()
                company = match_exp.group(2).strip()
                dates = match_exp.group(3).split("-")
                start = normalize_date(dates[0].strip()) or "2000-01"
                end = normalize_date(dates[1].strip()) if len(dates) > 1 else None
                exp_entries.append({
                    "company": company,
                    "title": title,
                    "start": start,
                    "end": end,
                    "summary": line
                })
        profile["experience"] = exp_entries
        
        if lines:
            for line in lines[:8]:
                if any(kw in line.lower() for kw in ["engineer", "developer", "architect", "manager", "lead"]):
                    profile["headline"] = line
                    break
                    
        # Provenance
        method = "agent-extractor"
        for field in ["full_name", "emails", "phones", "location", "links", "headline", "skills", "experience", "education"]:
            if profile[field]:
                profile["provenance"].append({
                    "field": field,
                    "source": filename,
                    "method": method
                })
                
        return profile

    def _map_to_canonical(self, raw_json: Dict[str, Any], filename: str) -> Dict[str, Any]:
        profile = create_empty_canonical_profile()
        profile["full_name"] = str(raw_json.get("full_name") or "")
        
        emails = raw_json.get("emails") or []
        profile["emails"] = list(set([str(e).lower().strip() for e in emails if e]))
        
        phones = raw_json.get("phones") or []
        profile["phones"] = list(set([normalize_phone(str(p)) for p in phones if normalize_phone(str(p))]))
        
        loc = raw_json.get("location") or {}
        profile["location"]["city"] = loc.get("city")
        profile["location"]["region"] = loc.get("region")
        profile["location"]["country"] = normalize_country(loc.get("country"))
        
        links = raw_json.get("links") or {}
        profile["links"]["linkedin"] = links.get("linkedin")
        profile["links"]["github"] = links.get("github")
        profile["links"]["portfolio"] = links.get("portfolio")
        profile["links"]["other"] = links.get("other") or []
        
        profile["headline"] = raw_json.get("headline")
        profile["years_experience"] = raw_json.get("years_experience")
        
        raw_skills = raw_json.get("skills") or []
        skills = []
        for s in raw_skills:
            if isinstance(s, str):
                skills.append({
                    "name": s,
                    "confidence": SOURCE_AUTHORITY["recruiter_notes"],
                    "sources": [filename]
                })
            elif isinstance(s, dict) and "name" in s:
                skills.append({
                    "name": s["name"],
                    "confidence": s.get("confidence") or SOURCE_AUTHORITY["recruiter_notes"],
                    "sources": [filename]
                })
        profile["skills"] = skills
        
        raw_exp = raw_json.get("experience") or []
        exp = []
        for e in raw_exp:
            exp.append({
                "company": e.get("company") or "Unknown",
                "title": e.get("title") or "Employee",
                "start": normalize_date(e.get("start")) or "2000-01",
                "end": normalize_date(e.get("end")),
                "summary": e.get("summary")
            })
        profile["experience"] = exp
        
        raw_edu = raw_json.get("education") or []
        edu = []
        for ed in raw_edu:
            edu.append({
                "institution": ed.get("institution") or "Unknown",
                "degree": ed.get("degree"),
                "field": ed.get("field"),
                "end_year": int(ed.get("end_year")) if ed.get("end_year") else None
            })
        profile["education"] = edu
        
        # Provenance
        method = "agent-extractor"
        for field in ["full_name", "emails", "phones", "location", "links", "headline", "years_experience", "skills", "experience", "education"]:
            if profile[field]:
                profile["provenance"].append({
                    "field": field,
                    "source": filename,
                    "method": method
                })
                
        return profile


class AlignmentAgent:
    """Maps custom keys from ATS JSON structures using LangChain."""
    
    def run(self, raw_data: Dict[str, Any], filename: str, api_key: str = "", model_name: str = "") -> Dict[str, Any]:
        api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
        
        if api_key:
            system_prompt = (
                "You are an Alignment Agent. You will map a non-canonical, custom JSON schema representing "
                "candidate information to our target canonical schema. Standardize phone numbers, dates, and countries. "
                "Output raw JSON matching the canonical schema only."
            )
            prompt = f"Align this source data to canonical schema:\n\n{json.dumps(raw_data)}"
            llm_output = call_langchain_gemini(prompt, system_prompt, api_key, model_name)
            if llm_output:
                try:
                    cleaned_json = CriticAgent().clean_and_parse_json(llm_output)
                    if cleaned_json:
                        return ExtractorAgent()._map_to_canonical(cleaned_json, filename)
                except Exception:
                    pass
                    
        # Fallback recursive aligner
        return self._align_heuristically(raw_data, filename)

    def _align_heuristically(self, data: Dict[str, Any], filename: str) -> Dict[str, Any]:
        profile = create_empty_canonical_profile()
        flat_data = {}
        
        def flatten(d, prefix=""):
            for k, v in d.items():
                flat_key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    flatten(v, flat_key)
                else:
                    flat_data[flat_key] = v
                    
        flatten(data)
        
        for fk, val in flat_data.items():
            k_lower = fk.lower()
            if "name" in k_lower and ("full" in k_lower or k_lower == "name" or "candidate" in k_lower) and not profile["full_name"]:
                profile["full_name"] = str(val)
            elif "email" in k_lower:
                if isinstance(val, list):
                    profile["emails"].extend([str(v).lower().strip() for v in val if v])
                elif isinstance(val, str):
                    profile["emails"].append(val.lower().strip())
            elif "phone" in k_lower or "mobile" in k_lower or "tele" in k_lower or "contact" in k_lower:
                norm = normalize_phone(str(val))
                if norm:
                    profile["phones"].append(norm)
            elif "city" in k_lower:
                profile["location"]["city"] = str(val)
            elif "region" in k_lower or "state" in k_lower:
                profile["location"]["region"] = str(val)
            elif "country" in k_lower:
                profile["location"]["country"] = normalize_country(str(val))
            elif "linkedin" in k_lower and isinstance(val, str):
                profile["links"]["linkedin"] = val
            elif "github" in k_lower and isinstance(val, str):
                profile["links"]["github"] = val
            elif "portfolio" in k_lower and isinstance(val, str):
                profile["links"]["portfolio"] = val
            elif "headline" in k_lower or "title" in k_lower or "role" in k_lower:
                if not profile["headline"] and isinstance(val, str):
                    profile["headline"] = val
                    
        for k, val in data.items():
            k_lower = k.lower()
            if isinstance(val, list):
                if any(x in k_lower for x in ["exp", "work", "history", "job"]):
                    for item in val:
                        if isinstance(item, dict):
                            company = ""
                            title = ""
                            start = "2000-01"
                            end = None
                            summary = ""
                            for sub_k, sub_v in item.items():
                                sub_k_l = sub_k.lower()
                                if any(x in sub_k_l for x in ["company", "employer"]):
                                    company = str(sub_v)
                                elif any(x in sub_k_l for x in ["title", "role", "position"]):
                                    title = str(sub_v)
                                elif "start" in sub_k_l:
                                    start = normalize_date(str(sub_v)) or "2000-01"
                                elif "end" in sub_k_l:
                                    end = normalize_date(str(sub_v))
                                elif any(x in sub_k_l for x in ["desc", "summary", "resp"]):
                                    summary = str(sub_v)
                            if company or title:
                                profile["experience"].append({
                                    "company": company or "Unknown",
                                    "title": title or "Employee",
                                    "start": start,
                                    "end": end,
                                    "summary": summary
                                })
                elif any(x in k_lower for x in ["edu", "school", "degree"]):
                    for item in val:
                        if isinstance(item, dict):
                            inst = ""
                            deg = None
                            fld = None
                            ey = None
                            for sub_k, sub_v in item.items():
                                sub_k_l = sub_k.lower()
                                if any(x in sub_k_l for x in ["school", "institution", "university"]):
                                    inst = str(sub_v)
                                elif "degree" in sub_k_l:
                                    deg = str(sub_v)
                                elif any(x in sub_k_l for x in ["field", "major", "subject"]):
                                    fld = str(sub_v)
                                elif any(x in sub_k_l for x in ["end", "year", "grad"]):
                                    try:
                                        ey_match = re.search(r"\b(\d{4})\b", str(sub_v))
                                        if ey_match:
                                            ey = int(ey_match.group(1))
                                    except ValueError:
                                        pass
                            if inst:
                                profile["education"].append({
                                    "institution": inst,
                                    "degree": deg,
                                    "field": fld,
                                    "end_year": ey
                                })
                elif "skills" in k_lower:
                    for item in val:
                        if isinstance(item, str):
                            profile["skills"].append({
                                "name": item,
                                "confidence": SOURCE_AUTHORITY["ats_json"],
                                "sources": [filename]
                            })
                        elif isinstance(item, dict) and "name" in item:
                            profile["skills"].append({
                                "name": item["name"],
                                "confidence": item.get("confidence") or SOURCE_AUTHORITY["ats_json"],
                                "sources": [filename]
                            })
                            
        profile["emails"] = list(set(profile["emails"]))
        profile["phones"] = list(set(profile["phones"]))
        
        # Provenance
        method = "agent-alignment"
        for field in ["full_name", "emails", "phones", "location", "links", "headline", "skills", "experience", "education"]:
            if profile[field]:
                profile["provenance"].append({
                    "field": field,
                    "source": filename,
                    "method": method
                })
                
        return profile


class ConflictAgent:
    """Resolves candidate identity overlaps."""
    
    def is_same_candidate(self, cand_a: Dict[str, Any], cand_b: Dict[str, Any]) -> Tuple[bool, float]:
        # 1. Emails overlap
        emails_a = set(cand_a.get("emails") or [])
        emails_b = set(cand_b.get("emails") or [])
        if emails_a.intersection(emails_b):
            return True, 1.0
            
        # 2. Phones overlap
        phones_a = set(cand_a.get("phones") or [])
        phones_b = set(cand_b.get("phones") or [])
        if phones_a.intersection(phones_b):
            return True, 1.0
            
        # 3. Social profiles overlap
        links_a = cand_a.get("links") or {}
        links_b = cand_b.get("links") or {}
        for platform in ["linkedin", "github"]:
            la = (links_a.get(platform) or "").strip().lower()
            lb = (links_b.get(platform) or "").strip().lower()
            if la and lb and la == lb:
                return True, 1.0
                
        # 4. Name similarity + context overlapping
        name_a = (cand_a.get("full_name") or "").strip().lower()
        name_b = (cand_b.get("full_name") or "").strip().lower()
        
        if not name_a or not name_b:
            return False, 0.0
            
        tokens_a = set(re.findall(r"\w+", name_a))
        tokens_b = set(re.findall(r"\w+", name_b))
        tokens_a = {t for t in tokens_a if len(t) > 1}
        tokens_b = {t for t in tokens_b if len(t) > 1}
        
        if not tokens_a or not tokens_b:
            return False, 0.0
            
        common_tokens = tokens_a.intersection(tokens_b)
        smaller_len = min(len(tokens_a), len(tokens_b))
        token_similarity = len(common_tokens) / smaller_len if smaller_len > 0 else 0.0
        
        if token_similarity >= 0.75:
            # Overlapping experience
            companies_a = {exp.get("company", "").lower().strip() for exp in cand_a.get("experience") or [] if exp.get("company")}
            companies_b = {exp.get("company", "").lower().strip() for exp in cand_b.get("experience") or [] if exp.get("company")}
            companies_a = {c for c in companies_a if c and c not in ("unknown", "")}
            companies_b = {c for c in companies_b if c and c not in ("unknown", "")}
            if companies_a.intersection(companies_b):
                return True, 0.90
                
            # Same location
            loc_a = cand_a.get("location") or {}
            loc_b = cand_b.get("location") or {}
            if loc_a.get("country") and loc_b.get("country") and loc_a.get("country") == loc_b.get("country"):
                if loc_a.get("city") and loc_b.get("city") and loc_a.get("city").lower().strip() == loc_b.get("city").lower().strip():
                    return True, 0.85
                    
            # Same school
            edu_a = {ed.get("institution", "").lower().strip() for ed in cand_a.get("education") or [] if ed.get("institution")}
            edu_b = {ed.get("institution", "").lower().strip() for ed in cand_b.get("education") or [] if ed.get("institution")}
            edu_a = {i for i in edu_a if i and i not in ("unknown", "")}
            edu_b = {i for i in edu_b if i and i not in ("unknown", "")}
            if edu_a.intersection(edu_b):
                return True, 0.80
                
            # Same skills
            skills_a = {s.get("name", "").lower().strip() for s in cand_a.get("skills") or [] if s.get("name")}
            skills_b = {s.get("name", "").lower().strip() for s in cand_b.get("skills") or [] if s.get("name")}
            if len(skills_a.intersection(skills_b)) >= 2:
                return True, 0.80
                
        return False, 0.0


class CriticAgent:
    """Validates schema structure and corrects text/json junk."""
    
    def clean_and_parse_json(self, raw_str: str) -> Optional[Dict[str, Any]]:
        if not raw_str:
            return None
        cleaned = raw_str.strip()
        if cleaned.startswith("```"):
            match = re.search(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
            if match:
                cleaned = match.group(1).strip()
        cleaned = re.sub(r"//.*$", "", cleaned, flags=re.MULTILINE)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match_braces = re.search(r"(\{.*\})", cleaned, re.DOTALL)
            if match_braces:
                try:
                    return json.loads(match_braces.group(1))
                except json.JSONDecodeError:
                    pass
            return None
            
    def validate_and_correct(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(profile.get("emails"), list):
            profile["emails"] = []
        profile["emails"] = [str(e).lower().strip() for e in profile["emails"] if e]
        
        if not isinstance(profile.get("phones"), list):
            profile["phones"] = []
        corrected_phones = []
        for p in profile["phones"]:
            norm = normalize_phone(str(p))
            if norm and norm not in corrected_phones:
                corrected_phones.append(norm)
        profile["phones"] = corrected_phones
        
        if not isinstance(profile.get("location"), dict):
            profile["location"] = {"city": None, "region": None, "country": None}
        profile["location"]["country"] = normalize_country(profile["location"].get("country"))
        
        if not isinstance(profile.get("links"), dict):
            profile["links"] = {"linkedin": None, "github": None, "portfolio": None, "other": []}
        if not isinstance(profile["links"].get("other"), list):
            profile["links"]["other"] = []
            
        if not isinstance(profile.get("experience"), list):
            profile["experience"] = []
        for exp in profile["experience"]:
            if isinstance(exp, dict):
                exp["start"] = normalize_date(exp.get("start")) or "2000-01"
                exp["end"] = normalize_date(exp.get("end"))
                exp["company"] = str(exp.get("company") or "Unknown")
                exp["title"] = str(exp.get("title") or "Employee")
                exp["summary"] = exp.get("summary")
                
        if not isinstance(profile.get("education"), list):
            profile["education"] = []
        for edu in profile["education"]:
            if isinstance(edu, dict):
                edu["institution"] = str(edu.get("institution") or "Unknown")
                edu["degree"] = edu.get("degree")
                edu["field"] = edu.get("field")
                if edu.get("end_year") is not None:
                    try:
                        edu["end_year"] = int(edu["end_year"])
                    except ValueError:
                        edu["end_year"] = None
                        
        if not isinstance(profile.get("skills"), list):
            profile["skills"] = []
            
        if not isinstance(profile.get("candidate_id"), str) or not profile["candidate_id"]:
            import uuid
            profile["candidate_id"] = str(uuid.uuid4())
            
        if profile.get("years_experience") is not None:
            try:
                profile["years_experience"] = float(profile["years_experience"])
            except ValueError:
                profile["years_experience"] = None
                
        return profile

    def check_for_violations(self, profile: Dict[str, Any]) -> List[str]:
        """Returns a list of errors/violations in the candidate profile."""
        violations = []
        if not profile.get("full_name"):
            violations.append("Candidate full_name is missing or empty.")
            
        for i, email in enumerate(profile.get("emails", [])):
            if "@" not in email:
                violations.append(f"Invalid email structure at index {i}: '{email}'")
                
        for i, phone in enumerate(profile.get("phones", [])):
            if not phone.startswith("+") or len(phone) < 8:
                violations.append(f"Phone number '{phone}' does not meet strict E.164 formatting.")
                
        loc = profile.get("location") or {}
        country = loc.get("country")
        if country and (len(country) != 2 or not country.isupper()):
            violations.append(f"Country code '{country}' must be ISO-3166 alpha-2 format.")
            
        for exp in profile.get("experience", []):
            start = exp.get("start")
            if start and not re.match(r"^\d{4}-\d{2}$", start):
                violations.append(f"Experience start date '{start}' is not YYYY-MM formatted.")
            end = exp.get("end")
            if end and not re.match(r"^\d{4}-\d{2}$", end):
                violations.append(f"Experience end date '{end}' is not YYYY-MM formatted.")
                
        return violations


# ==========================================
# 2. LANGGRAPH NODE IMPLEMENTATIONS
# ==========================================

def ingest_node(state: CandidateGraphState) -> Dict[str, Any]:
    """Ingests files from the specified batch folder. Supports JSON, CSV, TXT, PDF, DOCX."""
    inputs_dir = state.get("inputs_dir")
    logs = (state.get("execution_logs") or []) + ["[Node: Ingest] Scanning batch directory..."]

    if not os.path.exists(inputs_dir) or not os.path.isdir(inputs_dir):
        return {
            "raw_files": [],
            "execution_logs": logs + [f"[Node: Ingest] Error: Directory '{inputs_dir}' not found."]
        }

    RESUME_EXTENSIONS = {".pdf", ".docx", ".doc"}
    TEXT_EXTENSIONS   = {".json", ".csv", ".txt", ".md"}

    files = sorted(os.listdir(inputs_dir))
    raw_files = []

    for file_name in files:
        file_path = os.path.join(inputs_dir, file_name)
        if not os.path.isfile(file_path):
            continue

        ext = os.path.splitext(file_name)[1].lower()

        try:
            if ext in RESUME_EXTENSIONS:
                # Binary resume files – use resume_parser to extract text
                from src.resume_parser import extract_resume_text
                content = extract_resume_text(file_path)
                src_type = "resume_pdf" if ext == ".pdf" else "resume_docx"
                raw_files.append({
                    "file_name": file_name,
                    "content": content,
                    "type": src_type,
                })
                logs.append(f"[Node: Ingest] Parsed resume '{file_name}' as {src_type} ({len(content)} chars extracted)")

            elif ext in TEXT_EXTENSIONS:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                src_type = detect_source_type(file_name, content[:500])
                raw_files.append({
                    "file_name": file_name,
                    "content": content,
                    "type": src_type,
                })
                logs.append(f"[Node: Ingest] Loaded '{file_name}' ({src_type})")

            else:
                logs.append(f"[Node: Ingest] Skipped unsupported file type '{file_name}' ({ext})")

        except Exception as e:
            logs.append(f"[Node: Ingest] Skipping '{file_name}': {e}")

    logs.append(f"[Node: Ingest] Ingestion complete. Loaded {len(raw_files)} files.")
    return {
        "raw_files": raw_files,
        "execution_logs": logs,
    }

def parse_node(state: CandidateGraphState) -> Dict[str, Any]:
    """Runs Extraction/Alignment nodes on raw files."""
    raw_files = state.get("raw_files") or []
    api_key = state.get("api_key", "")
    model_name = state.get("model_name", "")
    
    logs = (state.get("execution_logs") or []) + [f"[Node: Parse] Extracting attributes using model: {model_name or 'Local Heuristics'}"]
    extracted = []
    
    extractor = ExtractorAgent()
    aligner = AlignmentAgent()
    critic = CriticAgent()
    
    for file_info in raw_files:
        fn = file_info["file_name"]
        content = file_info["content"]
        src_type = file_info["type"]
        
        logs.append(f"[Node: Parse] Processing '{fn}'...")
        
        try:
            if src_type == "recruiter_csv":
                # Deterministic parsing for tabular structured rows
                import io
                import csv
                delimiter = "\t" if "\t" in content else ","
                reader = csv.reader(io.StringIO(content), delimiter=delimiter)
                headers = [h.strip().lower() for h in next(reader)]
                
                required_cols = {"name", "email", "phone", "current_company", "title"}
                header_set = set(headers)
                missing = required_cols - header_set
                if missing:
                    logs.append(f"[Node: Parse] CSV '{fn}' missing headers {missing}, skipping.")
                    continue
                    
                for row_idx, row in enumerate(reader):
                    if not row or len(row) < len(headers):
                        continue
                    row_dict = {headers[i]: row[i].strip() for i in range(len(headers)) if i < len(row)}
                    
                    profile = create_empty_canonical_profile()
                    profile["full_name"] = row_dict.get("name") or ""
                    email = row_dict.get("email")
                    if email:
                        profile["emails"] = [email.lower().strip()]
                    phone = row_dict.get("phone")
                    if phone:
                        norm_p = normalize_phone(phone)
                        if norm_p:
                            profile["phones"] = [norm_p]
                            
                    comp = row_dict.get("current_company")
                    ttl = row_dict.get("title")
                    if comp or ttl:
                        profile["headline"] = ttl
                        profile["experience"].append({
                            "company": comp or "Unknown",
                            "title": ttl or "Employee",
                            "start": "2000-01",
                            "end": None,
                            "summary": f"Imported from CSV row {row_idx+2}"
                        })
                        
                    # Provenance
                    for field in ["full_name", "emails", "phones", "headline", "experience"]:
                        if profile[field]:
                            profile["provenance"].append({
                                "field": field,
                                "source": fn,
                                "method": "deterministic"
                            })
                    extracted.append(critic.validate_and_correct(profile))
                    
            elif src_type == "ats_json":
                raw_json = json.loads(content)
                profile = aligner.run(raw_json, fn, api_key, model_name)
                extracted.append(critic.validate_and_correct(profile))
                
            elif src_type in ("github_api", "linkedin_api"):
                raw_json = json.loads(content)
                profile = create_empty_canonical_profile()
                
                if src_type == "github_api":
                    profile["full_name"] = raw_json.get("name") or ""
                    profile["headline"] = raw_json.get("bio")
                    login = raw_json.get("login")
                    if login:
                        profile["links"]["github"] = f"https://github.com/{login}"
                    elif raw_json.get("html_url"):
                        profile["links"]["github"] = raw_json.get("html_url")
                        
                    loc = raw_json.get("location")
                    if isinstance(loc, dict):
                        profile["location"]["city"] = loc.get("city")
                        profile["location"]["region"] = loc.get("region")
                        profile["location"]["country"] = normalize_country(loc.get("country"))
                    elif isinstance(loc, str):
                        parts = [p.strip() for p in loc.split(",")]
                        if len(parts) > 1:
                            profile["location"]["city"] = parts[0]
                            profile["location"]["country"] = normalize_country(parts[1])
                        else:
                            profile["location"]["city"] = parts[0]
                            
                    langs = raw_json.get("languages") or []
                    for l in langs:
                        profile["skills"].append({
                            "name": str(l),
                            "confidence": SOURCE_AUTHORITY["github_api"],
                            "sources": [fn]
                        })
                else: # linkedin_api
                    profile["full_name"] = raw_json.get("name") or ""
                    profile["headline"] = raw_json.get("headline")
                    profile["links"]["linkedin"] = raw_json.get("linkedin_url")
                    
                    exp_list = raw_json.get("experience") or []
                    for exp in exp_list:
                        profile["experience"].append({
                            "company": exp.get("company") or "Unknown",
                            "title": exp.get("title") or "Employee",
                            "start": normalize_date(exp.get("start")) or "2000-01",
                            "end": normalize_date(exp.get("end")),
                            "summary": exp.get("summary")
                        })
                        
                for field in ["full_name", "emails", "phones", "headline", "links", "skills", "experience"]:
                    if profile[field]:
                        profile["provenance"].append({
                            "field": field,
                            "source": fn,
                            "method": "deterministic"
                        })
                extracted.append(critic.validate_and_correct(profile))
                
            else: # unstructured text / notes
                profile = extractor.run(content, fn, api_key, model_name)
                extracted.append(critic.validate_and_correct(profile))
                
        except Exception as e:
            logs.append(f"[Node: Parse] Failed parsing file '{fn}': {e}")
            
    logs.append(f"[Node: Parse] Ingestion parse complete. Got {len(extracted)} intermediate candidate records.")
    return {
        "extracted_profiles": extracted,
        "execution_logs": logs
    }

def scrape_node(state: CandidateGraphState) -> Dict[str, Any]:
    """Scans parsed profiles for GitHub and LinkedIn URLs, scrapes them in real-time, and adds to extraction pool."""
    extracted = state.get("extracted_profiles") or []
    api_key = state.get("api_key", "")
    model_name = state.get("model_name", "")
    logs = (state.get("execution_logs") or []) + ["[Node: Scrape] Initializing real-time profile web scrapers..."]
    
    from src.scraper import fetch_realtime_profile_data
    extractor = ExtractorAgent()
    critic = CriticAgent()
    
    scraped_profiles = []
    seen_urls = set()
    
    for prof in extracted:
        links = prof.get("links", {})
        urls_to_scrape = []
        if links.get("github"): urls_to_scrape.append(links["github"])
        if links.get("linkedin"): urls_to_scrape.append(links["linkedin"])
        
        for url in urls_to_scrape:
            if url in seen_urls: continue
            seen_urls.add(url)
            
            logs.append(f"[Node: Scrape] Fetching live data from {url}")
            raw_text, src_type = fetch_realtime_profile_data(url)
            
            if raw_text:
                logs.append(f"[Node: Scrape] Successfully scraped from {src_type}")
                # Parse scraped text back into canonical schema
                # We use a synthetic filename so it hits the correct SOURCE_AUTHORITY weight
                virtual_filename = f"scrape:{src_type}_{len(seen_urls)}.txt"
                new_prof = extractor.run(raw_text, virtual_filename, api_key, model_name)
                
                # Overwrite provenance to be scraping method
                for prov in new_prof.get("provenance", []):
                    prov["method"] = src_type
                scraped_profiles.append(critic.validate_and_correct(new_prof))
            else:
                logs.append(f"[Node: Scrape] Scrape failed or empty for {url}")
                
    logs.append(f"[Node: Scrape] Scraping complete. Generated {len(scraped_profiles)} new profiles.")
    
    return {
        "extracted_profiles": extracted + scraped_profiles,
        "execution_logs": logs
    }

def fuse_node(state: CandidateGraphState) -> Dict[str, Any]:
    """Combines and merges intermediate candidate profiles using Source Authority weights."""
    extracted = state.get("extracted_profiles") or []
    logs = (state.get("execution_logs") or []) + ["[Node: Fuse] Aggregating candidate profiles and resolving identity conflicts..."]
    
    conflict_agent = ConflictAgent()
    critic = CriticAgent()
    
    fused_pool: Dict[str, Dict[str, Any]] = {}
    field_auths: Dict[str, Dict[str, float]] = {}
    cand_srcs: Dict[str, set] = {}
    
    for incoming in extracted:
        # Match against pool
        matched_id = None
        for cid, existing in fused_pool.items():
            is_same, _ = conflict_agent.is_same_candidate(existing, incoming)
            if is_same:
                matched_id = cid
                break
                
        # Determine source authority
        src_file = "unknown"
        if incoming.get("provenance"):
            src_file = incoming["provenance"][0]["source"]
        src_type = detect_source_type(src_file)
        auth_score = SOURCE_AUTHORITY.get(src_type, 0.60)
        
        if matched_id is None:
            # Create new identity
            cid = incoming["candidate_id"]
            fused_pool[cid] = incoming
            cand_srcs[cid] = {src_file}
            field_auths[cid] = {}
            for field in ["full_name", "location", "links", "headline", "years_experience", "experience", "education"]:
                if incoming.get(field):
                    field_auths[cid][field] = auth_score
            field_auths[cid]["emails"] = auth_score if incoming.get("emails") else 0.0
            field_auths[cid]["phones"] = auth_score if incoming.get("phones") else 0.0
            field_auths[cid]["skills"] = auth_score if incoming.get("skills") else 0.0
        else:
            # Merge candidate records
            cid = matched_id
            existing = fused_pool[cid]
            cand_srcs[cid].add(src_file)
            
            # Helper function to update single fields
            def merge_field(f_name, in_val):
                curr_auth = field_auths[cid].get(f_name, 0.0)
                if in_val is not None and in_val != "":
                    if auth_score > curr_auth or (auth_score == curr_auth and not existing.get(f_name)):
                        existing[f_name] = in_val
                        field_auths[cid][f_name] = auth_score
                        # Update provenance
                        for prov in existing["provenance"]:
                            if prov["field"] == f_name and prov["source"] == src_file:
                                return
                        existing["provenance"].append({
                            "field": f_name,
                            "source": src_file,
                            "method": "agent-alignment" if src_type == "ats_json" else "agent-extractor" if src_type in ("recruiter_notes", "resume_pdf", "resume_docx") else "deterministic"
                        })

            merge_field("full_name", incoming.get("full_name"))
            merge_field("headline", incoming.get("headline"))
            merge_field("years_experience", incoming.get("years_experience"))
            
            # Merge locations
            loc_existing = existing["location"]
            loc_incoming = incoming.get("location") or {}
            for loc_k in ["city", "region", "country"]:
                fk = f"location.{loc_k}"
                curr_auth = field_auths[cid].get(fk, 0.0)
                in_val = loc_incoming.get(loc_k)
                if in_val:
                    if auth_score > curr_auth or (auth_score == curr_auth and not loc_existing.get(loc_k)):
                        loc_existing[loc_k] = in_val
                        field_auths[cid][fk] = auth_score
                        existing["provenance"].append({"field": fk, "source": src_file, "method": "deterministic"})
                        
            # Merge links
            links_existing = existing["links"]
            links_incoming = incoming.get("links") or {}
            for lk in ["linkedin", "github", "portfolio"]:
                fk = f"links.{lk}"
                curr_auth = field_auths[cid].get(fk, 0.0)
                in_val = links_incoming.get(lk)
                if in_val:
                    if auth_score > curr_auth or (auth_score == curr_auth and not links_existing.get(lk)):
                        links_existing[lk] = in_val
                        field_auths[cid][fk] = auth_score
                        existing["provenance"].append({"field": fk, "source": src_file, "method": "deterministic"})
            for o in links_incoming.get("other") or []:
                if o not in links_existing["other"]:
                    links_existing["other"].append(o)
                    
            # Merge emails
            for e in incoming.get("emails") or []:
                if e not in existing["emails"]:
                    existing["emails"].append(e)
            if incoming.get("emails"):
                field_auths[cid]["emails"] = max(field_auths[cid].get("emails", 0.0), auth_score)
                
            # Merge phones
            for p in incoming.get("phones") or []:
                if p not in existing["phones"]:
                    existing["phones"].append(p)
            if incoming.get("phones"):
                field_auths[cid]["phones"] = max(field_auths[cid].get("phones", 0.0), auth_score)
                
            # Merge skills
            for sk in incoming.get("skills") or []:
                sk_name = sk["name"].lower().strip()
                found = False
                for ex_sk in existing["skills"]:
                    if ex_sk["name"].lower().strip() == sk_name:
                        found = True
                        if src_file not in ex_sk["sources"]:
                            ex_sk["sources"].append(src_file)
                        ex_sk["confidence"] = max(ex_sk["confidence"], auth_score)
                        break
                if not found:
                    existing["skills"].append({
                        "name": sk["name"],
                        "confidence": auth_score,
                        "sources": [src_file]
                    })
            if incoming.get("skills"):
                field_auths[cid]["skills"] = max(field_auths[cid].get("skills", 0.0), auth_score)
                
            # Merge experiences
            for exp in incoming.get("experience") or []:
                comp = exp.get("company", "").lower().strip()
                title = exp.get("title", "").lower().strip()
                match_exp = None
                for ex_exp in existing["experience"]:
                    if comp in ex_exp.get("company", "").lower().strip() and comp not in ("", "unknown"):
                        if title in ex_exp.get("title", "").lower().strip() or ex_exp.get("start") == exp.get("start"):
                            match_exp = ex_exp
                            break
                if match_exp:
                    curr_auth = field_auths[cid].get("experience", 0.0)
                    if auth_score > curr_auth:
                        match_exp.update(exp)
                else:
                    existing["experience"].append(exp)
            if incoming.get("experience"):
                field_auths[cid]["experience"] = max(field_auths[cid].get("experience", 0.0), auth_score)
                
            # Merge education
            for edu in incoming.get("education") or []:
                inst = edu.get("institution", "").lower().strip()
                match_edu = None
                for ex_edu in existing["education"]:
                    if inst in ex_edu.get("institution", "").lower().strip() and inst not in ("", "unknown"):
                        match_edu = ex_edu
                        break
                if match_edu:
                    curr_auth = field_auths[cid].get("education", 0.0)
                    if auth_score > curr_auth:
                        match_edu.update(edu)
                else:
                    existing["education"].append(edu)
            if incoming.get("education"):
                field_auths[cid]["education"] = max(field_auths[cid].get("education", 0.0), auth_score)

    # Re-calculate composite trust score for each fused candidate
    for cid, profile in fused_pool.items():
        auths = field_auths[cid]
        src_cnt = len(cand_srcs[cid])
        
        fields = [
            "full_name", "emails", "phones", "location.country", "links.linkedin",
            "headline", "years_experience", "skills", "experience", "education"
        ]
        
        f_scores = []
        for f in fields:
            if f.startswith("location"):
                f_scores.append(max(auths.get("location.city", 0.0), auths.get("location.region", 0.0), auths.get("location.country", 0.0)))
            elif f.startswith("links"):
                f_scores.append(max(auths.get("links.linkedin", 0.0), auths.get("links.github", 0.0), auths.get("links.portfolio", 0.0)))
            else:
                f_scores.append(auths.get(f, 0.0))
                
        base_score = sum(f_scores) / len(fields)
        overall = base_score * (1.0 + (src_cnt - 1) / 10.0)
        profile["overall_confidence"] = min(round(overall, 4), 1.0)
        
    logs.append(f"[Node: Fuse] Resolved identity grouping. Fused into {len(fused_pool)} unique candidate records.")
    return {
        "fused_profiles": list(fused_pool.values()),
        "execution_logs": logs
    }

def critic_node(state: CandidateGraphState) -> Dict[str, Any]:
    """Critic Agent validating profiles and recording feedback logs."""
    fused = state.get("fused_profiles") or []
    logs = (state.get("execution_logs") or []) + ["[Node: Critic] Auditing canonical schemas for type bounds and formatting issues..."]
    
    critic = CriticAgent()
    feedback = {}
    
    for profile in fused:
        cid = profile["candidate_id"]
        # Standardize first
        critic.validate_and_correct(profile)
        # Check violations
        violations = critic.check_for_violations(profile)
        if violations:
            feedback[cid] = violations
            logs.append(f"[Node: Critic] Verification failed for '{profile.get('full_name') or cid}': {', '.join(violations)}")
        else:
            logs.append(f"[Node: Critic] Verified successfully: '{profile.get('full_name') or cid}'")
            
    return {
        "critic_feedback": feedback,
        "execution_logs": logs
    }

def correct_node(state: CandidateGraphState) -> Dict[str, Any]:
    """Self-Correction Node feeding error feedback back to LangChain to re-parse."""
    feedback = state.get("critic_feedback") or {}
    fused = state.get("fused_profiles") or []
    extracted = state.get("extracted_profiles") or []
    
    api_key = state.get("api_key", "")
    model_name = state.get("model_name", "")
    attempts = state.get("self_correction_attempts", 0) + 1
    
    logs = (state.get("execution_logs") or []) + [f"[Node: Correction] Attempt #{attempts} - Correcting parsing errors with LLM feedback loop..."]
    
    if not api_key:
        logs.append("[Node: Correction] Missing API key for self-correction. Performing programmatic corrections.")
        # Programmatic correction: Critic validate_and_correct cleans up whatever it can
        critic = CriticAgent()
        for profile in fused:
            critic.validate_and_correct(profile)
        return {
            "critic_feedback": {},
            "self_correction_attempts": attempts,
            "execution_logs": logs + ["[Node: Correction] Programmatic correction complete."]
        }
        
    # Re-run LLM extraction with error context for failed candidate profiles
    for cid, errors in feedback.items():
        # Find intermediate profile that was fused into this
        candidate = next((p for p in fused if p["candidate_id"] == cid), None)
        if not candidate:
            continue
            
        logs.append(f"[Node: Correction] Asking LLM to fix issues for '{candidate.get('full_name') or cid}': {errors}")
        
        system_instruction = (
            "You are a validation correction agent. You have been given a candidate JSON profile "
            "that contains structure, type, or formatting violations, alongside a list of validation errors. "
            "Your job is to fix these violations and output a clean, compliant target JSON schema. "
            "Do not invent any information. Standardize inputs to E.164, YYYY-MM dates, and ISO-3166-1 alpha-2 codes. "
            "Output valid schema JSON only."
        )
        
        prompt = (
            f"Validation errors detected:\n{json.dumps(errors, indent=2)}\n\n"
            f"Original candidate data containing errors:\n{json.dumps(candidate, indent=2)}\n\n"
            f"Please output a corrected candidate JSON profile matching canonical specifications."
        )
        
        llm_output = call_langchain_gemini(prompt, system_instruction, api_key, model_name)
        if llm_output:
            try:
                corrected_json = CriticAgent().clean_and_parse_json(llm_output)
                if corrected_json:
                    # Overwrite profile in extracted lists to trigger clean re-fusion
                    # Find candidate in extracted by match email/name
                    match_found = False
                    for i, ext in enumerate(extracted):
                        # Match on name overlap or email overlap
                        emails_overlap = set(ext.get("emails") or []).intersection(set(candidate.get("emails") or []))
                        if ext.get("full_name") == candidate.get("full_name") or emails_overlap:
                            # Map corrected fields to intermediate schema
                            source_file = ext["provenance"][0]["source"] if ext.get("provenance") else "corrected_agent"
                            mapped = ExtractorAgent()._map_to_canonical(corrected_json, source_file)
                            # update provenance method
                            for p in mapped["provenance"]:
                                p["method"] = "agent-critic-correction"
                            extracted[i] = mapped
                            match_found = True
                            logs.append(f"[Node: Correction] Corrected candidate details updated in ingestion pool.")
                            break
                    if not match_found:
                        mapped = ExtractorAgent()._map_to_canonical(corrected_json, "corrected_agent")
                        extracted.append(mapped)
            except Exception as e:
                logs.append(f"[Node: Correction] Failed self-correction parsing: {e}")
                
    return {
        "extracted_profiles": extracted,
        "critic_feedback": {}, # Clear feedback to avoid infinite loops
        "self_correction_attempts": attempts,
        "execution_logs": logs
    }

def route_critic(state: CandidateGraphState) -> Literal["correct", "end"]:
    """Conditional routing edge deciding if correction is needed."""
    feedback = state.get("critic_feedback") or {}
    attempts = state.get("self_correction_attempts", 0)
    
    if feedback and attempts < 2:
        return "correct"
    return "end"


# ==========================================
# 3. LANGGRAPH BUILDER & COMPILER
# ==========================================

def build_candidate_graph():
    """Compiles the LangGraph candidate processing state machine."""
    builder = StateGraph(CandidateGraphState)
    
    # Add Nodes
    builder.add_node("ingest", ingest_node)
    builder.add_node("parse", parse_node)
    builder.add_node("scrape", scrape_node)
    builder.add_node("fuse", fuse_node)
    builder.add_node("critic", critic_node)
    builder.add_node("correct", correct_node)
    
    # Add Edges
    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "parse")
    builder.add_edge("parse", "scrape")
    builder.add_edge("scrape", "fuse")
    builder.add_edge("fuse", "critic")
    
    # Add Conditional Edge from Critic Node
    builder.add_conditional_edges(
        "critic",
        route_critic,
        {
            "correct": "correct",
            "end": END
        }
    )
    
    # Loop from Correction Node back to Fusion Node to re-merge
    builder.add_edge("correct", "fuse")
    
    return builder.compile()

# Compile global state graph instance
candidate_graph = build_candidate_graph()
