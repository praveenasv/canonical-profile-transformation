import unittest
from src.agents import ExtractorAgent, AlignmentAgent, ConflictAgent, CriticAgent

class TestAgents(unittest.TestCase):
    def setUp(self):
        self.extractor = ExtractorAgent()
        self.alignment = AlignmentAgent()
        self.conflict = ConflictAgent()
        self.critic = CriticAgent()

    def test_extractor_agent_heuristics(self):
        raw_text = (
            "Candidate: Kathirvel Subramanian\n"
            "Email: kathir@example.com\n"
            "Phone: (123) 456-7890\n"
            "LinkedIn: https://linkedin.com/in/kathirvel\n\n"
            "Software Engineer at Google (2020 - 2022)\n"
            "Skills: Python, JavaScript, Docker, AWS"
        )
        profile = self.extractor.run(raw_text, "notes.txt")
        
        self.assertEqual(profile["full_name"], "Kathirvel Subramanian")
        self.assertIn("kathir@example.com", profile["emails"])
        self.assertIn("+11234567890", profile["phones"])
        self.assertEqual(profile["links"]["linkedin"], "https://linkedin.com/in/kathirvel")
        
        # Check skills
        skill_names = [s["name"] for s in profile["skills"]]
        self.assertIn("Python", skill_names)
        self.assertIn("JavaScript", skill_names)
        self.assertIn("Docker", skill_names)
        self.assertIn("AWS", skill_names)
        
        # Check experience
        self.assertTrue(len(profile["experience"]) > 0)
        self.assertEqual(profile["experience"][0]["company"], "Google")
        self.assertEqual(profile["experience"][0]["title"], "Software Engineer")
        self.assertEqual(profile["experience"][0]["start"], "2020-01")
        self.assertEqual(profile["experience"][0]["end"], "2022-01")

    def test_alignment_agent_heuristics(self):
        ats_json = {
            "candidate_full_name": "Jane Doe",
            "contact_info": {
                "emails": ["jane@example.com"],
                "tele_num": "555-019-2834"
            },
            "job_history": [
                {
                    "employer": "Tech Corp",
                    "role": "Staff Architect",
                    "start_date": "2018-05",
                    "end_date": "Present",
                    "desc": "Designed enterprise systems"
                }
            ],
            "skills": ["Java", "Spring Boot", "SQL"]
        }
        profile = self.alignment.run(ats_json, "ats_dump.json")
        
        self.assertEqual(profile["full_name"], "Jane Doe")
        self.assertIn("jane@example.com", profile["emails"])
        self.assertIn("+15550192834", profile["phones"])
        self.assertEqual(profile["experience"][0]["company"], "Tech Corp")
        self.assertEqual(profile["experience"][0]["title"], "Staff Architect")
        self.assertEqual(profile["experience"][0]["start"], "2018-05")
        self.assertIsNone(profile["experience"][0]["end"])
        self.assertEqual(profile["experience"][0]["summary"], "Designed enterprise systems")

    def test_conflict_agent(self):
        cand_a = {
            "full_name": "Kathirvel Subramanian",
            "emails": ["kathir@example.com"],
            "phones": ["+11234567890"],
            "experience": [{"company": "Google"}],
            "education": []
        }
        cand_b = {
            "full_name": "Kathirvel S.",
            "emails": ["kathir.s@company.com"],
            "phones": [],
            "experience": [{"company": "Google"}],
            "education": []
        }
        cand_c = {
            "full_name": "Jane Doe",
            "emails": ["jane@example.com"],
            "phones": [],
            "experience": [],
            "education": []
        }
        
        # Match by email overlap
        match_ab, _ = self.conflict.is_same_candidate(cand_a, cand_a)
        self.assertTrue(match_ab)
        
        # Match by similar name + overlapping company
        match_name_comp, _ = self.conflict.is_same_candidate(cand_a, cand_b)
        self.assertTrue(match_name_comp)
        
        # No match
        match_ac, _ = self.conflict.is_same_candidate(cand_a, cand_c)
        self.assertFalse(match_ac)

    def test_critic_agent_clean_and_parse_json(self):
        polluted = "```json\n{\n  \"full_name\": \"John Doe\"\n}\n```"
        parsed = self.critic.clean_and_parse_json(polluted)
        self.assertEqual(parsed["full_name"], "John Doe")
        
        with_comments = "{\n  // This is a comment\n  \"key\": \"value\"\n}"
        parsed = self.critic.clean_and_parse_json(with_comments)
        self.assertEqual(parsed["key"], "value")

if __name__ == "__main__":
    unittest.main()
