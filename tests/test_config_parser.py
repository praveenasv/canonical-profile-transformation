import unittest
from src.config_parser import RuntimeConfigParser, get_by_path

class TestConfigParser(unittest.TestCase):
    def test_get_by_path_helper(self):
        cand = {
            "emails": ["kathir@example.com", "other@example.com"],
            "location": {"city": "Boston", "country": "US"},
            "skills": [{"name": "Python"}, {"name": "Go"}]
        }
        
        self.assertEqual(get_by_path(cand, "emails[0]"), "kathir@example.com")
        self.assertEqual(get_by_path(cand, "emails[1]"), "other@example.com")
        self.assertEqual(get_by_path(cand, "location.city"), "Boston")
        self.assertEqual(get_by_path(cand, "skills[0].name"), "Python")
        self.assertEqual(get_by_path(cand, "skills[1].name"), "Go")
        self.assertIsNone(get_by_path(cand, "emails[2]"))
        self.assertIsNone(get_by_path(cand, "location.region"))

    def test_reshape_subset_and_metadata_toggling(self):
        cand = {
            "candidate_id": "uuid-1",
            "full_name": "Kathirvel",
            "emails": ["kathir@example.com"],
            "provenance": [{"field": "full_name", "source": "notes.txt"}],
            "overall_confidence": 0.85
        }
        
        config = {
            "include": ["candidate_id", "full_name", "emails"],
            "show_provenance": False,
            "show_overall_confidence": True
        }
        
        parser = RuntimeConfigParser()
        parser.config = config
        reshaped = parser.reshape_single_candidate(cand)
        
        self.assertEqual(reshaped["candidate_id"], "uuid-1")
        self.assertEqual(reshaped["full_name"], "Kathirvel")
        self.assertIn("emails", reshaped)
        self.assertNotIn("provenance", reshaped)
        self.assertNotIn("overall_confidence", reshaped) # Excluded because not in 'include'

    def test_reshape_field_remapping(self):
        cand = {
            "full_name": "Kathirvel",
            "emails": ["kathir@example.com", "second@example.com"],
            "location": {"country": "US"}
        }
        
        config = {
            "include": ["primary_email", "country_code", "full_name"],
            "mappings": {
                "emails[0]": "primary_email",
                "location.country": "country_code"
            }
        }
        
        parser = RuntimeConfigParser()
        parser.config = config
        reshaped = parser.reshape_single_candidate(cand)
        
        self.assertEqual(reshaped["primary_email"], "kathir@example.com")
        self.assertEqual(reshaped["country_code"], "US")
        self.assertEqual(reshaped["full_name"], "Kathirvel")
        self.assertNotIn("emails", reshaped)
        self.assertNotIn("location", reshaped)

    def test_missing_field_interceptors(self):
        cand = {
            "full_name": "Kathirvel",
            "emails": [],
            "headline": None
        }
        
        # 1. Null option
        parser = RuntimeConfigParser()
        parser.config = {"on_missing": "null"}
        reshaped = parser.reshape_single_candidate(cand)
        self.assertIsNone(reshaped["emails"])
        self.assertIsNone(reshaped["headline"])
        
        # 2. Omit option
        parser.config = {"on_missing": "omit"}
        reshaped = parser.reshape_single_candidate(cand)
        self.assertNotIn("emails", reshaped)
        self.assertNotIn("headline", reshaped)
        
        # 3. Error option
        parser.config = {"on_missing": "error"}
        with self.assertRaises(ValueError):
            parser.reshape_single_candidate(cand)

if __name__ == "__main__":
    unittest.main()
