import json
import logging
from pathlib import Path
from typing import Optional

from .ner import BiomedicalNER
from .relations import RelationExtractor

logger = logging.getLogger(__name__)

class NLPExtractionPipeline:
    """
    Coordinates loading cleaned text chunks, applying NER, extracting relations,
    and saving the structured results.
    """
    def __init__(self, model_name: str = "en_core_sci_sm"):
        logger.info(f"Loading NLP model: {model_name}...")
        self.ner = BiomedicalNER(model_name)
        # We inject the loaded spacy model into the relation extractor for efficiency
        self.relations = RelationExtractor(model_name)
        self.relations.nlp = self.ner.nlp
        self.relations.matcher = __import__("spacy.matcher", fromlist=["Matcher"]).Matcher(self.ner.nlp.vocab)
        self.relations._setup_rules()
        logger.info("NLP pipeline initialized successfully.")

    def process_chunk(self, chunk: dict, stats: dict) -> dict | None:
        """Extract one chunk so callers can stream data from a file or database."""
        section = chunk.get("section", "")
        text = chunk.get("text", "")
        if not text:
            stats["skipped_chunks"] += 1
            return None

        source_drug = chunk.get("generic_name") or chunk.get("brand_name") or "Unknown"
        entities = self.ner.extract_entities(text)
        stats["entities_extracted"] += len(entities)

        interactions = []
        if any(
            keyword in section.lower()
            for keyword in ("interaction", "warning", "contraindication")
        ):
            interactions = self.relations.extract_interactions(
                text, source_drug_name=source_drug
            )
            stats["interactions_extracted"] += len(interactions)

        stats["chunks_processed"] += 1
        return {
            "chunk_id": chunk.get("chunk_id", ""),
            "source_drug": source_drug,
            "section": section,
            "entities": entities,
            "interactions": interactions,
        }

    def process_file(
        self,
        input_file: str,
        output_file: str,
        limit: Optional[int] = None
    ) -> dict:
        """
        Process a chunks JSONL file and write extracted entities/relations.
        """
        in_path = Path(input_file)
        out_path = Path(output_file)
        
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        stats = {
            "chunks_processed": 0,
            "entities_extracted": 0,
            "interactions_extracted": 0,
            "skipped_chunks": 0
        }

        with open(in_path, 'r', encoding='utf-8') as infile, \
             open(out_path, 'w', encoding='utf-8') as outfile:
            
            for line_idx, line in enumerate(infile):
                if limit and line_idx >= limit:
                    break
                    
                line = line.strip()
                if not line:
                    continue
                    
                chunk = json.loads(line)
                
                result = self.process_chunk(chunk, stats)
                if result is None:
                    continue
                
                outfile.write(json.dumps(result) + "\n")
                
                if stats["chunks_processed"] % 500 == 0:
                    logger.info(f"Processed {stats['chunks_processed']} chunks...")
                    
        logger.info(f"NLP Extraction complete. Stats: {stats}")
        return stats
