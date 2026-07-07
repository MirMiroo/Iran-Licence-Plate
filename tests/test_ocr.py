import unittest
from core.ocr_engine import PersianOCREngine

class TestOCR(unittest.TestCase):
    def setUp(self):
        # Initialize without loading models for fast testing
        self.engine = PersianOCREngine(use_char_yolo=False, gpu=False)
        # Mock the reader to prevent EasyOCR from initializing
        self.engine.reader = None

    def test_is_valid_iran_plate(self):
        # Valid patterns
        self.assertTrue(self.engine._is_valid_iran_plate("12ب34567"))
        self.assertTrue(self.engine._is_valid_iran_plate("99ا12345"))
        self.assertTrue(self.engine._is_valid_iran_plate("11ی12345"))
        
        # Invalid lengths
        self.assertFalse(self.engine._is_valid_iran_plate("12ب3456"))
        self.assertFalse(self.engine._is_valid_iran_plate("12ب345678"))
        
        # Invalid patterns (repeated chars)
        self.assertFalse(self.engine._is_valid_iran_plate("11111111"))
        self.assertFalse(self.engine._is_valid_iran_plate("12بببب67"))
        
        # Invalid format
        self.assertFalse(self.engine._is_valid_iran_plate("ب1234567"))
        self.assertFalse(self.engine._is_valid_iran_plate("12345ب67"))

    def test_normalize_plate_text(self):
        self.assertEqual(self.engine._normalize_plate_text("١٢ي٣٤٥٦٧"), "12ی34567")
        self.assertEqual(self.engine._normalize_plate_text("12ك34567"), "12ک34567")
        self.assertEqual(self.engine._normalize_plate_text("12 ب 345 67"), "12ب34567")

if __name__ == '__main__':
    unittest.main()
