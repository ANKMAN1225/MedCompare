import unittest
from unittest.mock import patch, mock_open
import json

from medcompare.nlp.ner import BiomedicalNER
from medcompare.nlp.relations import RelationExtractor
from medcompare.nlp.pipeline import NLPExtractionPipeline

class TestNLP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialize the NER and relations extractor once for all tests to save time
        # This assumes the model is installed in the test environment
        try:
            cls.pipeline = NLPExtractionPipeline(model_name="en_core_sci_sm")
            cls.ner = cls.pipeline.ner
            cls.relations = cls.pipeline.relations
        except RuntimeError as e:
            raise unittest.SkipTest(f"Skipping NLP tests because model could not be loaded: {e}")

    def test_ner_extraction(self):
        text = "The patient was prescribed 500mg of aspirin for their headache."
        entities = self.ner.extract_entities(text)
        
        # 'aspirin' and 'headache' are usually picked up by scispacy as ENTITY
        entity_texts = [e['text'].lower() for e in entities]
        self.assertTrue(any("aspirin" in e for e in entity_texts), f"Aspirin not found in {entity_texts}")
        self.assertTrue(any("headache" in e for e in entity_texts), f"Headache not found in {entity_texts}")

    def test_relation_extraction_avoid(self):
        text = "Patients should avoid concomitant use of ibuprofen."
        interactions = self.relations.extract_interactions(text, source_drug_name="UnknownDrug")
        
        self.assertTrue(len(interactions) > 0, "No interaction found")
        # Should extract ibuprofen as target
        target_entities = [i['target_entity'].lower() for i in interactions]
        self.assertTrue(any("ibuprofen" in t for t in target_entities), f"ibuprofen not in {target_entities}")
        self.assertEqual(interactions[0]['relation_type'], "AVOID_USE")

    def test_relation_extraction_interact(self):
        text = "This medication interacts with grapefruit juice and paracetamol."
        interactions = self.relations.extract_interactions(text, source_drug_name="UnknownDrug")
        
        self.assertTrue(len(interactions) > 0, "No interaction found")
        target_entities = [i['target_entity'].lower() for i in interactions]
        # Should at least find paracetamol and grapefruit juice
        self.assertTrue(any("paracetamol" in t for t in target_entities), f"paracetamol not in {target_entities}")

    @patch("pathlib.Path.mkdir")
    def test_pipeline_processing(self, mock_mkdir):
        chunk_data = {
            "chunk_id": "test_chunk_1",
            "section": "drug_interactions",
            "text": "Avoid concomitant use of paracetamol with alcohol.",
            "brand_name": "Tylenol",
            "generic_name": "Acetaminophen"
        }
        
        mock_in = json.dumps(chunk_data) + "\n"
        
        # Test the process_file method with mocked files
        with patch("builtins.open", mock_open(read_data=mock_in)) as mocked_file:
            stats = self.pipeline.process_file("dummy_in.jsonl", "dummy_out.jsonl", limit=1)
            
            self.assertEqual(stats["chunks_processed"], 1)
            self.assertTrue(stats["entities_extracted"] > 0)
            self.assertTrue(stats["interactions_extracted"] > 0)
            
            # Check if output was written
            handle = mocked_file()
            written_lines = [call_args[0][0] for call_args in handle.write.call_args_list]
            self.assertTrue(len(written_lines) > 0)
            
            output_json = json.loads(written_lines[0])
            self.assertEqual(output_json["chunk_id"], "test_chunk_1")
            self.assertTrue(len(output_json["interactions"]) > 0)
            self.assertEqual(output_json["interactions"][0]["source_entity"], "Acetaminophen")

if __name__ == '__main__':
    unittest.main()
