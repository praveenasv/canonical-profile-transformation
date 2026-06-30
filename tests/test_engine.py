import unittest
from src.engine import CandidateFusionEngine
from src.schema import SOURCE_AUTHORITY

class TestEngine(unittest.TestCase):
    def setUp(self):
        self.engine = CandidateFusionEngine()

    def test_single_candidate_fusion_authority_rules(self):
        # 1. Ingest low authority notes profile
        notes_profile = {
            "candidate_id": "test-uuid",
            "full_name": "Kathir S.",
            "emails": ["kathir@example.com"],
            "phones": [],
            "location": {"city": "Boston", "region": "MA", "country": None},
            "links": {"linkedin": None, "github": None, "portfolio": None, "other": []},
            "headline": "Developer",
            "years_experience": 2,
            "skills": [{"name": "Python", "confidence": 0.60, "sources": ["notes.txt"]}],
            "experience": [],
            "education": [],
            "provenance": [],
            "overall_confidence": 0.0
        }
        
        self.engine._fuse_candidate(notes_profile, "notes.txt", "recruiter_notes")
        fused = self.engine.fused_candidates["test-uuid"]
        self.assertEqual(fused["full_name"], "Kathir S.")
        self.assertEqual(fused["headline"], "Developer")
        self.assertEqual(fused["location"]["city"], "Boston")
        
        # 2. Ingest higher authority ATS profile (should overwrite some fields)
        ats_profile = {
            "candidate_id": "another-uuid", # Match will be resolved by ConflictAgent
            "full_name": "Kathirvel Subramanian",
            "emails": ["kathir@example.com"], # Match hook
            "phones": ["+11234567890"],
            "location": {"city": "San Francisco", "region": "CA", "country": "US"},
            "links": {"linkedin": "https://linkedin.com/in/kathirvel", "github": None, "portfolio": None, "other": []},
            "headline": "Lead Engineer",
            "years_experience": 5,
            "skills": [{"name": "Python", "confidence": 0.85, "sources": ["ats.json"]}, {"name": "Go", "confidence": 0.85, "sources": ["ats.json"]}],
            "experience": [],
            "education": [],
            "provenance": [],
            "overall_confidence": 0.0
        }
        
        self.engine._fuse_candidate(ats_profile, "ats.json", "ats_json")
        fused = self.engine.fused_candidates["test-uuid"]
        
        # Check overwrite fields (full_name, headline, years_experience should update due to ATS having higher authority)
        self.assertEqual(fused["full_name"], "Kathirvel Subramanian")
        self.assertEqual(fused["headline"], "Lead Engineer")
        self.assertEqual(fused["years_experience"], 5)
        
        # Check merging collections
        self.assertIn("+11234567890", fused["phones"])
        
        # Check location merging
        self.assertEqual(fused["location"]["city"], "San Francisco")
        self.assertEqual(fused["location"]["country"], "US")
        
        # Check skills union & confidence promotion
        skill_names = {s["name"] for s in fused["skills"]}
        self.assertIn("Python", skill_names)
        self.assertIn("Go", skill_names)
        
        python_skill = next(s for s in fused["skills"] if s["name"] == "Python")
        self.assertEqual(python_skill["confidence"], 0.85) # Promoted from 0.60
        self.assertIn("notes.txt", python_skill["sources"])
        self.assertIn("ats.json", python_skill["sources"])

    def test_overall_confidence_formula(self):
        # Insert a candidate that has been merged across 2 files
        self.engine.fused_candidates["test-cid"] = {
            "candidate_id": "test-cid",
            "full_name": "Kathirvel",
            "emails": ["kathir@example.com"],
            "phones": ["+11234567890"],
            "location": {"city": "SF", "region": "CA", "country": "US"},
            "links": {"linkedin": "link", "github": None, "portfolio": None, "other": []},
            "headline": "Lead",
            "years_experience": 5,
            "skills": [{"name": "Python", "confidence": 0.85, "sources": ["ats.json"]}],
            "experience": [{"company": "Google"}],
            "education": [],
            "provenance": [],
            "overall_confidence": 0.0
        }
        
        # Set authorities for fields
        self.engine.candidate_sources["test-cid"] = {"ats.json", "notes.txt"} # 2 sources
        
        # Let's say all populated fields have authority of 0.85, empty ones have 0.0
        # Fields:
        # full_name (0.85), emails (0.85), phones (0.85), location (0.85), links (0.85),
        # headline (0.85), years_experience (0.85), skills (0.85), experience (0.85), education (0.0)
        # Sum of confidences: 9 fields * 0.85 = 7.65
        # Total fields: 10
        # Base: 7.65 / 10 = 0.765
        # Bonus for 2 sources: (1 + (2 - 1)/10) = 1.1
        # Overall: 0.765 * 1.1 = 0.8415
        
        self.engine.field_authorities["test-cid"] = {
            "full_name": 0.85,
            "emails": 0.85,
            "phones": 0.85,
            "location.city": 0.85,
            "location.region": 0.85,
            "location.country": 0.85,
            "links.linkedin": 0.85,
            "headline": 0.85,
            "years_experience": 0.85,
            "skills": 0.85,
            "experience": 0.85,
            "education": 0.0
        }
        
        self.engine._update_overall_confidence("test-cid")
        fused = self.engine.fused_candidates["test-cid"]
        self.assertAlmostEqual(fused["overall_confidence"], 0.8415, places=4)

if __name__ == "__main__":
    unittest.main()
