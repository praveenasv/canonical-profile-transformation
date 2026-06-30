import os
import csv
import json
import math
from typing import Dict, Any, List, Set, Tuple
from src.schema import create_empty_canonical_profile, SOURCE_AUTHORITY, detect_source_type
from src.normalizer import normalize_phone, normalize_date, normalize_country
from src.agents import ExtractorAgent, AlignmentAgent, ConflictAgent, CriticAgent

class CandidateFusionEngine:
    def __init__(self):
        self.extractor_agent = ExtractorAgent()
        self.alignment_agent = AlignmentAgent()
        self.conflict_agent = ConflictAgent()
        self.critic_agent = CriticAgent()
        # Stores the current state of fused candidates: candidate_id -> profile dict
        self.fused_candidates: Dict[str, Dict[str, Any]] = {}
        # Tracks field-level source authority scores for each candidate:
        # candidate_id -> field_name -> authority float
        self.field_authorities: Dict[str, Dict[str, float]] = {}
        # Tracks unique contributing source filenames for each candidate:
        # candidate_id -> set of source filenames
        self.candidate_sources: Dict[str, Set[str]] = {}

    def process_batch_folder(self, folder_path: str) -> List[Dict[str, Any]]:
        """
        Runs the stateful LangGraph agentic pipeline to process the directory batch.
        """
        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"Input directory not found: {folder_path}")

        from src.agents import candidate_graph
        
        initial_state = {
            "inputs_dir": folder_path,
            "raw_files": [],
            "extracted_profiles": [],
            "fused_profiles": [],
            "critic_feedback": {},
            "execution_logs": [],
            "api_key": os.environ.get("GEMINI_API_KEY", ""),
            "model_name": os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"),
            "self_correction_attempts": 0
        }
        
        # Invoke LangGraph
        result = candidate_graph.invoke(initial_state)
        
        # Output execution logs
        for log in result.get("execution_logs", []):
            print(log)
            
        # Store fused candidates locally for compatibility
        self.fused_candidates = {c["candidate_id"]: c for c in result.get("fused_profiles", [])}
        
        return list(self.fused_candidates.values())

    def process_file(self, file_path: str, file_name: str):
        """
        Parses a single file, maps it to a canonical format, and fuses it.
        """
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        source_type = detect_source_type(file_name, content[:500])
        profiles_to_fuse: List[Dict[str, Any]] = []

        if source_type == "recruiter_csv":
            import io
            # Tabular structured rows
            # Try to sniff delimiter, default to comma
            delimiter = ","
            if "\t" in content:
                delimiter = "\t"
                
            reader = csv.reader(io.StringIO(content), delimiter=delimiter)
            try:
                headers = [h.strip().lower() for h in next(reader)]
            except StopIteration:
                raise ValueError("Empty CSV file")
                
            # Verify columns name, email, phone, current_company, title
            required_cols = {"name", "email", "phone", "current_company", "title"}
            # Check if all required cols exist
            header_set = set(headers)
            missing = required_cols - header_set
            if missing:
                # Fallback to column indices if header matches exactly
                raise ValueError(f"CSV missing columns: {missing}. Found headers: {headers}")

            for row_idx, row in enumerate(reader):
                if not row or len(row) < len(headers):
                    continue
                row_dict = {headers[i]: row[i].strip() for i in range(len(headers)) if i < len(row)}
                
                # Convert row_dict to canonical schema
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
                        "summary": f"Imported from Recruiter CSV Row {row_idx + 2}"
                    })
                    
                # Add initial provenance
                method = "deterministic"
                for field in ["full_name", "emails", "phones", "headline", "experience"]:
                    if profile[field]:
                        profile["provenance"].append({
                            "field": field,
                            "source": file_name,
                            "method": method
                        })
                profiles_to_fuse.append(profile)

        elif source_type == "ats_json":
            # ATS Json blob
            try:
                raw_json = json.loads(content)
            except json.JSONDecodeError as je:
                raise ValueError(f"Malformed ATS JSON: {je}")
                
            # Run alignment agent
            profile = self.alignment_agent.run(raw_json, file_name)
            profiles_to_fuse.append(profile)

        elif source_type in ("github_api", "linkedin_api"):
            # Semi-structured JSON profiles
            try:
                raw_json = json.loads(content)
            except json.JSONDecodeError as je:
                raise ValueError(f"Malformed Profile JSON: {je}")
                
            profile = create_empty_canonical_profile()
            method = "deterministic"
            
            if source_type == "github_api":
                profile["full_name"] = raw_json.get("name") or ""
                profile["headline"] = raw_json.get("bio")
                
                # Check for github url link
                login = raw_json.get("login")
                if login:
                    profile["links"]["github"] = f"https://github.com/{login}"
                elif raw_json.get("html_url"):
                    profile["links"]["github"] = raw_json.get("html_url")
                    
                # Extract location if nested dict or string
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
                        
                # languages as skills
                langs = raw_json.get("languages") or []
                for l in langs:
                    profile["skills"].append({
                        "name": str(l),
                        "confidence": SOURCE_AUTHORITY["github_api"],
                        "sources": [file_name]
                    })
            else: # linkedin_api
                profile["full_name"] = raw_json.get("name") or ""
                profile["headline"] = raw_json.get("headline")
                profile["links"]["linkedin"] = raw_json.get("linkedin_url")
                
                # parse experience
                exp_list = raw_json.get("experience") or []
                for exp in exp_list:
                    profile["experience"].append({
                        "company": exp.get("company") or "Unknown",
                        "title": exp.get("title") or "Employee",
                        "start": normalize_date(exp.get("start")) or "2000-01",
                        "end": normalize_date(exp.get("end")),
                        "summary": exp.get("summary")
                    })
                    
            # Populate basic provenance for non-empty items
            for field in ["full_name", "emails", "phones", "headline", "links", "skills", "experience"]:
                if profile[field]:
                    profile["provenance"].append({
                        "field": field,
                        "source": file_name,
                        "method": method
                    })
            profiles_to_fuse.append(profile)

        else:
            # Unstructured text or recruiter notes / resumes
            profile = self.extractor_agent.run(content, file_name)
            profiles_to_fuse.append(profile)

        # Process and merge profiles
        for profile in profiles_to_fuse:
            # Clean and correct profile first using CriticAgent
            clean_profile = self.critic_agent.validate_and_correct(profile)
            self._fuse_candidate(clean_profile, file_name, source_type)

    def _fuse_candidate(self, incoming: Dict[str, Any], file_name: str, source_type: str):
        """
        Deduplicates and merges the incoming profile into the existing pool.
        """
        matched_id = None
        
        # Check against existing fused candidates using ConflictAgent
        for cid, existing in self.fused_candidates.items():
            is_same, confidence = self.conflict_agent.is_same_candidate(existing, incoming)
            if is_same:
                matched_id = cid
                break
                
        auth_score = SOURCE_AUTHORITY.get(source_type, 0.60)
        
        if matched_id is None:
            # New unique candidate detected
            cid = incoming["candidate_id"]
            self.fused_candidates[cid] = incoming
            self.candidate_sources[cid] = {file_name}
            
            # Initialize authorities tracking
            self.field_authorities[cid] = {}
            for field in ["full_name", "location", "links", "headline", "years_experience", "experience", "education"]:
                if incoming.get(field):
                    self.field_authorities[cid][field] = auth_score
                    
            # For list collections, initialize authority as dict/list references
            self.field_authorities[cid]["emails"] = auth_score if incoming.get("emails") else 0.0
            self.field_authorities[cid]["phones"] = auth_score if incoming.get("phones") else 0.0
            self.field_authorities[cid]["skills"] = auth_score if incoming.get("skills") else 0.0
        else:
            # Existing candidate match - Merge details!
            existing = self.fused_candidates[matched_id]
            self.candidate_sources[matched_id].add(file_name)
            
            # Merge logic per field based on Source Authority Ranking
            # 1. full_name
            self._fuse_single_value_field(matched_id, "full_name", incoming.get("full_name"), file_name, auth_score, source_type)
            
            # 2. headline
            self._fuse_single_value_field(matched_id, "headline", incoming.get("headline"), file_name, auth_score, source_type)
            
            # 3. years_experience
            self._fuse_single_value_field(matched_id, "years_experience", incoming.get("years_experience"), file_name, auth_score, source_type)
            
            # 4. location (merge nested fields individually)
            loc_existing = existing["location"]
            loc_incoming = incoming.get("location") or {}
            for k in ["city", "region", "country"]:
                cur_field_key = f"location.{k}"
                # Get sub-field authority
                curr_auth = self.field_authorities[matched_id].get(cur_field_key, 0.0)
                in_val = loc_incoming.get(k)
                if in_val:
                    if auth_score > curr_auth or (auth_score == curr_auth and not loc_existing.get(k)):
                        loc_existing[k] = in_val
                        self.field_authorities[matched_id][cur_field_key] = auth_score
                        self._update_provenance(existing, cur_field_key, file_name, source_type)
                        
            # 5. links (merge nested fields individually)
            links_existing = existing["links"]
            links_incoming = incoming.get("links") or {}
            for k in ["linkedin", "github", "portfolio"]:
                cur_field_key = f"links.{k}"
                curr_auth = self.field_authorities[matched_id].get(cur_field_key, 0.0)
                in_val = links_incoming.get(k)
                if in_val:
                    if auth_score > curr_auth or (auth_score == curr_auth and not links_existing.get(k)):
                        links_existing[k] = in_val
                        self.field_authorities[matched_id][cur_field_key] = auth_score
                        self._update_provenance(existing, cur_field_key, file_name, source_type)
            # links.other (merge unique lists)
            other_incoming = links_incoming.get("other") or []
            for l in other_incoming:
                if l not in links_existing["other"]:
                    links_existing["other"].append(l)
                    self._update_provenance(existing, "links.other", file_name, source_type)
                    
            # 6. emails (union unique emails)
            in_emails = incoming.get("emails") or []
            for e in in_emails:
                if e not in existing["emails"]:
                    existing["emails"].append(e)
                    self._update_provenance(existing, "emails", file_name, source_type)
            if in_emails:
                self.field_authorities[matched_id]["emails"] = max(self.field_authorities[matched_id].get("emails", 0.0), auth_score)
                
            # 7. phones (union unique phones)
            in_phones = incoming.get("phones") or []
            for p in in_phones:
                if p not in existing["phones"]:
                    existing["phones"].append(p)
                    self._update_provenance(existing, "phones", file_name, source_type)
            if in_phones:
                self.field_authorities[matched_id]["phones"] = max(self.field_authorities[matched_id].get("phones", 0.0), auth_score)
                
            # 8. skills (deduplicate and update confidence/sources)
            in_skills = incoming.get("skills") or []
            for sk_in in in_skills:
                sk_name_lower = sk_in["name"].lower().strip()
                # Check if already present in existing skills
                found = False
                for sk_ex in existing["skills"]:
                    if sk_ex["name"].lower().strip() == sk_name_lower:
                        found = True
                        # Append file_name to sources if not already there
                        if file_name not in sk_ex["sources"]:
                            sk_ex["sources"].append(file_name)
                        # Set confidence to max authority
                        sk_ex["confidence"] = max(sk_ex["confidence"], auth_score)
                        break
                if not found:
                    existing["skills"].append({
                        "name": sk_in["name"],
                        "confidence": auth_score,
                        "sources": [file_name]
                    })
            if in_skills:
                self.field_authorities[matched_id]["skills"] = max(self.field_authorities[matched_id].get("skills", 0.0), auth_score)
                self._update_provenance(existing, "skills", file_name, source_type)
                
            # 9. experience (deduplicate timeline)
            in_exp = incoming.get("experience") or []
            for exp_in in in_exp:
                comp_in = exp_in.get("company", "").lower().strip()
                title_in = exp_in.get("title", "").lower().strip()
                
                # Check for highly similar work records to avoid duplication
                matched_exp = None
                for exp_ex in existing["experience"]:
                    comp_ex = exp_ex.get("company", "").lower().strip()
                    title_ex = exp_ex.get("title", "").lower().strip()
                    # Match if companies overlap heavily and either start date or title matches
                    if (comp_in in comp_ex or comp_ex in comp_in) and comp_in not in ("", "unknown"):
                        if title_in in title_ex or title_ex in title_in or exp_ex.get("start") == exp_in.get("start"):
                            matched_exp = exp_ex
                            break
                            
                if matched_exp:
                    # Update matched experience with highest authority info
                    curr_exp_auth = self.field_authorities[matched_id].get("experience", 0.0)
                    if auth_score > curr_exp_auth:
                        # Overwrite fields with incoming values
                        matched_exp["company"] = exp_in.get("company")
                        matched_exp["title"] = exp_in.get("title")
                        matched_exp["start"] = exp_in.get("start")
                        matched_exp["end"] = exp_in.get("end") or matched_exp["end"]
                        matched_exp["summary"] = exp_in.get("summary") or matched_exp["summary"]
                        self._update_provenance(existing, "experience", file_name, source_type)
                else:
                    existing["experience"].append(exp_in)
                    self._update_provenance(existing, "experience", file_name, source_type)
            if in_exp:
                self.field_authorities[matched_id]["experience"] = max(self.field_authorities[matched_id].get("experience", 0.0), auth_score)
                
            # 10. education (deduplicate timeline)
            in_edu = incoming.get("education") or []
            for edu_in in in_edu:
                inst_in = edu_in.get("institution", "").lower().strip()
                deg_in = (edu_in.get("degree") or "").lower().strip()
                
                matched_edu = None
                for edu_ex in existing["education"]:
                    inst_ex = edu_ex.get("institution", "").lower().strip()
                    deg_ex = (edu_ex.get("degree") or "").lower().strip()
                    if (inst_in in inst_ex or inst_ex in inst_in) and inst_in not in ("", "unknown"):
                        if not deg_in or not deg_ex or deg_in in deg_ex or deg_ex in deg_in:
                            matched_edu = edu_ex
                            break
                            
                if matched_edu:
                    curr_edu_auth = self.field_authorities[matched_id].get("education", 0.0)
                    if auth_score > curr_edu_auth:
                        matched_edu["institution"] = edu_in.get("institution")
                        matched_edu["degree"] = edu_in.get("degree") or matched_edu["degree"]
                        matched_edu["field"] = edu_in.get("field") or matched_edu["field"]
                        matched_edu["end_year"] = edu_in.get("end_year") or matched_edu["end_year"]
                        self._update_provenance(existing, "education", file_name, source_type)
                else:
                    existing["education"].append(edu_in)
                    self._update_provenance(existing, "education", file_name, source_type)
            if in_edu:
                self.field_authorities[matched_id]["education"] = max(self.field_authorities[matched_id].get("education", 0.0), auth_score)

    def _fuse_single_value_field(self, cid: str, field_name: str, in_val: Any, file_name: str, auth_score: float, source_type: str):
        existing = self.fused_candidates[cid]
        curr_auth = self.field_authorities[cid].get(field_name, 0.0)
        
        if in_val is not None and in_val != "":
            if auth_score > curr_auth or (auth_score == curr_auth and not existing.get(field_name)):
                existing[field_name] = in_val
                self.field_authorities[cid][field_name] = auth_score
                self._update_provenance(existing, field_name, file_name, source_type)

    def _update_provenance(self, profile: Dict[str, Any], field_name: str, file_name: str, source_type: str):
        """
        Ensures provenance list updates accurately when field value changes or fuses.
        """
        # Determine the method based on source type
        method = "deterministic"
        if source_type in ("ats_json"):
            method = "agent-alignment"
        elif source_type in ("recruiter_notes", "resume_pdf", "resume_docx"):
            method = "agent-extractor"
            
        # Check if record already exists in provenance
        for prov in profile["provenance"]:
            if prov["field"] == field_name and prov["source"] == file_name:
                prov["method"] = method
                return
                
        profile["provenance"].append({
            "field": field_name,
            "source": file_name,
            "method": method
        })

    def _update_overall_confidence(self, cid: str):
        """
        Calculates candidate overall confidence using:
        Overall Confidence = (Sum(Field Confidences) / Total Fields) * (1 + (Sources - 1) / 10)
        Capped at 1.0.
        """
        profile = self.fused_candidates[cid]
        auths = self.field_authorities[cid]
        sources_count = len(self.candidate_sources[cid])
        
        # 10 fields tracked for confidence calculation:
        # full_name, emails, phones, location, links, headline, years_experience, skills, experience, education
        fields = [
            "full_name", "emails", "phones", "location.country", "links.linkedin", 
            "headline", "years_experience", "skills", "experience", "education"
        ]
        
        field_confidences = []
        for f in fields:
            # Check nested location and links keys specifically
            if f.startswith("location"):
                # Average confidence of city, region, country
                loc_c = max(auths.get("location.city", 0.0), auths.get("location.region", 0.0), auths.get("location.country", 0.0))
                field_confidences.append(loc_c)
            elif f.startswith("links"):
                # Max confidence of github, linkedin, portfolio
                link_c = max(auths.get("links.linkedin", 0.0), auths.get("links.github", 0.0), auths.get("links.portfolio", 0.0))
                field_confidences.append(link_c)
            else:
                # Direct check
                field_confidences.append(auths.get(f, 0.0))
                
        sum_confidences = sum(field_confidences)
        total_fields = len(fields) # exactly 10
        
        # Formula: (Sum Field Confidences / Total Fields) * (1 + (Sources - 1)/10)
        base_score = sum_confidences / total_fields
        source_bonus = 1.0 + ((sources_count - 1) / 10.0)
        overall = base_score * source_bonus
        
        # Cap confidence score at 1.0
        profile["overall_confidence"] = min(round(overall, 4), 1.0)
