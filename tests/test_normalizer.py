import unittest
from src.normalizer import normalize_phone, normalize_date, normalize_country

class TestNormalizer(unittest.TestCase):
    def test_phone_normalization(self):
        # US/North America phone numbers
        self.assertEqual(normalize_phone("(123) 456-7890"), "+11234567890")
        self.assertEqual(normalize_phone("1-123-456-7890"), "+11234567890")
        self.assertEqual(normalize_phone("1234567890"), "+11234567890")
        
        # International numbers
        self.assertEqual(normalize_phone("+91 99999-88888"), "+919999988888")
        self.assertEqual(normalize_phone("00441234567890"), "+441234567890")
        
        # Invalid phone numbers
        self.assertIsNone(normalize_phone("invalid"))
        self.assertIsNone(normalize_phone("123"))

    def test_date_normalization(self):
        # Standard formats
        self.assertEqual(normalize_date("2021-03-24"), "2021-03")
        self.assertEqual(normalize_date("2020/05/12"), "2020-05")
        
        # Month/Year words
        self.assertEqual(normalize_date("May 2018"), "2018-05")
        self.assertEqual(normalize_date("january 2020"), "2020-01")
        self.assertEqual(normalize_date("Jan-20"), "2020-01")
        self.assertEqual(normalize_date("December '99"), "1999-12")
        
        # Month/Year digits
        self.assertEqual(normalize_date("04/2019"), "2019-04")
        self.assertEqual(normalize_date("2022"), "2022-01")
        
        # Present/Current
        self.assertIsNone(normalize_date("Present"))
        self.assertIsNone(normalize_date("current"))
        self.assertIsNone(normalize_date("now"))

    def test_country_normalization(self):
        self.assertEqual(normalize_country("United States"), "US")
        self.assertEqual(normalize_country("USA"), "US")
        self.assertEqual(normalize_country("us"), "US")
        self.assertEqual(normalize_country("India"), "IN")
        self.assertEqual(normalize_country("in"), "IN")
        self.assertEqual(normalize_country("United Kingdom"), "GB")
        self.assertEqual(normalize_country("UK"), "GB")
        self.assertEqual(normalize_country("GB"), "GB")
        self.assertEqual(normalize_country("invalid_country"), None)

if __name__ == "__main__":
    unittest.main()
