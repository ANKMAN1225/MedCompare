"""Unit tests for US OpenFDA ingestion — normalization & canonical resolver."""

import unittest
from urllib.parse import parse_qs, urlparse

from medcompare.canonical import DrugRecord, DrugResolver, normalize_inn
from medcompare.ingestion.openfda import OpenFDAIngestor


class TestOpenFDARequestScope(unittest.TestCase):
    def test_initial_request_is_not_limited_to_named_labels(self) -> None:
        """Full ingestion must include labels lacking optional openfda names."""
        url = OpenFDAIngestor()._build_initial_url(limit=100)
        query = parse_qs(urlparse(url).query)

        self.assertEqual(query["limit"], ["100"])
        self.assertNotIn("search", query)


class TestInnNormalization(unittest.TestCase):
    def test_usan_to_inn(self) -> None:
        self.assertEqual(normalize_inn("acetaminophen"), "paracetamol")
        self.assertEqual(normalize_inn("paracetamol"), "paracetamol")
        self.assertEqual(normalize_inn("ibuprofen"), "ibuprofen")

    def test_brand_name_to_inn(self) -> None:
        self.assertEqual(normalize_inn("Dolo 650"), "paracetamol")
        self.assertEqual(normalize_inn("Tylenol"), "paracetamol")


class TestDrugResolver(unittest.TestCase):
    _SAMPLE_RECORDS = [
        {
            "region": "US",
            "brand_name": "Tylenol",
            "generic_name": "acetaminophen",
            "source": "openfda",
        },
        {
            "region": "US",
            "brand_name": "Advil",
            "generic_name": "ibuprofen",
            "source": "openfda",
        },
        {
            "region": "IN",
            "brand_name": "Dolo 650",
            "generic_name": "paracetamol",
            "manufacturer_name": "Micro Labs",
            "source": "abdm",
        },
    ]

    def setUp(self) -> None:
        self.resolver = DrugResolver(self._SAMPLE_RECORDS)

    def test_fuzzy_us_brand_lookup(self) -> None:
        results = self.resolver.resolve("tylenol", region="US")
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].brand_name, "Tylenol")
        self.assertEqual(results[0].inn, "paracetamol")

    def test_fuzzy_india_brand_lookup(self) -> None:
        results = self.resolver.resolve("dolo", region="IN")
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].brand_name, "Dolo 650")
        self.assertEqual(results[0].inn, "paracetamol")


if __name__ == "__main__":
    unittest.main()
