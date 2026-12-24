import unittest

from singlish import LangID, key_text, normalize, romanize


class SinglishTest(unittest.TestCase):
    def test_raw_text_is_unchanged(self):
        raw = "Machan kohedha?? aiyooo \U0001F600"
        self.assertEqual(normalize(raw)["raw"], raw)

    def test_elongation_folds(self):
        self.assertEqual(key_text("aiyooo"), key_text("aiyo"))

    def test_script_and_latin_meet_in_one_key(self):
        self.assertEqual(romanize("මම"), "mama")
        self.assertEqual(key_text("මම"), key_text("mama"))

    def test_language_tags(self):
        self.assertEqual(LangID().tag_sequence(["mata", "the", "123"]), ["si-latin", "en", "num"])


if __name__ == "__main__":
    unittest.main()
