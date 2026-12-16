"""Unit tests for label cleaning (HTML stripping) and recursive text chunking."""

import unittest

from medcompare.cleaning.chunker import RecursiveCharacterChunker
from medcompare.cleaning.text_cleaner import clean_label_record, strip_html


class TestHtmlCleaning(unittest.TestCase):
    def test_strips_tags_and_unescapes_entities(self) -> None:
        raw = "<p>Do <b>NOT</b> take with &amp; alcohol.</p>"
        self.assertEqual(strip_html(raw), "Do NOT take with & alcohol.")

    def test_empty_string(self) -> None:
        self.assertEqual(strip_html(""), "")

    def test_no_html(self) -> None:
        self.assertEqual(strip_html("Plain text"), "Plain text")


class TestLabelRecordCleaning(unittest.TestCase):
    _RAW = {
        "id": "abc123",
        "brand_name": ["<b>Tylenol</b>"],
        "generic_name": ["acetaminophen"],
        "manufacturer_name": ["Kenvue"],
        "indications_and_usage": ["<p>For temporary relief of minor aches.</p>"],
        "warnings": ["Do not use with other products containing acetaminophen."],
    }

    def test_brand_name_cleaned(self) -> None:
        record = clean_label_record(self._RAW)
        self.assertEqual(record["brand_name"], "Tylenol")

    def test_generic_name_cleaned(self) -> None:
        record = clean_label_record(self._RAW)
        self.assertEqual(record["generic_name"], "acetaminophen")

    def test_sections_populated(self) -> None:
        record = clean_label_record(self._RAW)
        self.assertIn("indications_and_usage", record["sections"])
        self.assertEqual(
            record["sections"]["indications_and_usage"],
            "For temporary relief of minor aches.",
        )
        self.assertIn("warnings", record["sections"])


class TestRecursiveChunker(unittest.TestCase):
    def test_short_text_returns_single_chunk(self) -> None:
        chunker = RecursiveCharacterChunker(chunk_size=500)
        chunks = chunker.split_text("Short text.")
        self.assertEqual(chunks, ["Short text."])

    def test_long_text_splits_below_chunk_size(self) -> None:
        chunker = RecursiveCharacterChunker(chunk_size=50, chunk_overlap=10)
        text = (
            "This is a long sentence meant to test recursive splitting. "
            "It should break cleanly on natural boundaries without cutting words."
        )
        chunks = chunker.split_text(text)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 60)

    def test_chunk_contains_section_metadata(self) -> None:
        chunker = RecursiveCharacterChunker(chunk_size=500)
        cleaned_record = {
            "id": "test001",
            "region": "US",
            "brand_name": "Tylenol",
            "generic_name": "acetaminophen",
            "sections": {"warnings": "Do not use with other medications."},
        }
        chunks = chunker.chunk_cleaned_record(cleaned_record)
        self.assertTrue(len(chunks) > 0)
        self.assertEqual(chunks[0].section, "warnings")
        self.assertEqual(chunks[0].brand_name, "Tylenol")
        self.assertEqual(chunks[0].region, "US")


if __name__ == "__main__":
    unittest.main()
