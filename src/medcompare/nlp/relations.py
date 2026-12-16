import spacy
from spacy.matcher import Matcher
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

@dataclass
class InteractionRecord:
    source_entity: str
    target_entity: str
    relation_type: str
    evidence_text: str

class RelationExtractor:
    """
    Extracts drug-drug interactions and other relations from text using 
    rule-based pattern matching over NER output.
    """
    def __init__(self, model_name: str = "en_core_sci_sm"):
        """
        Initialize with a spaCy model for dependency parsing and matching.
        We can reuse the same model as NER to avoid loading twice.
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            # We don't fail here to allow dependency injection of the nlp object
            # if passed externally later, but typically we load it.
            pass
            
        self.matcher = Matcher(self.nlp.vocab) if hasattr(self, 'nlp') else None
        self._setup_rules()
        
    def _setup_rules(self):
        """
        Set up basic template patterns for common drug interactions.
        """
        if not self.matcher:
            return
            
        # Pattern 1: "do not take with X", "avoid concomitant use of X"
        # We look for interaction keywords near entities.
        pattern_avoid = [
            {"LEMMA": {"IN": ["avoid", "contraindicate", "prohibit"]}},
            {"OP": "*"},
            {"ENT_TYPE": "ENTITY", "OP": "+"}
        ]
        
        # Pattern 2: "interacts with X", "interaction with X"
        pattern_interact = [
            {"LEMMA": {"IN": ["interact", "interaction"]}},
            {"LOWER": "with"},
            {"OP": "*"},
            {"ENT_TYPE": "ENTITY", "OP": "+"}
        ]
        
        # Note: scispacy's base en_core_sci_sm marks biomedical entities as "ENTITY".
        # We can use this to find targets.
        
        self.matcher.add("AVOID_USE", [pattern_avoid])
        self.matcher.add("INTERACTS_WITH", [pattern_interact])

    def extract_interactions(self, text: str, source_drug_name: str = "Unknown") -> List[Dict[str, Any]]:
        """
        Given a snippet of text from an interactions section, extract relationships.
        """
        if not text:
            return []

        doc = self.nlp(text)
        
        extracted = []
        seen_targets = set()
        
        avoid_lemmas = {"avoid", "contraindicate", "prohibit", "not"}
        interact_lemmas = {"interact", "interaction"}
        
        for sent in doc.sents:
            # Check for relationship keywords in this sentence
            sent_lemmas = {token.lemma_.lower() for token in sent}
            
            relation_type = None
            if sent_lemmas.intersection(avoid_lemmas):
                relation_type = "AVOID_USE"
            elif sent_lemmas.intersection(interact_lemmas):
                relation_type = "INTERACTS_WITH"
                
            if relation_type:
                # Find all entities in this sentence
                for ent in sent.ents:
                    target_clean = ent.text.lower().strip()
                    if target_clean and target_clean not in seen_targets and target_clean != source_drug_name.lower():
                        record = InteractionRecord(
                            source_entity=source_drug_name,
                            target_entity=ent.text,
                            relation_type=relation_type,
                            evidence_text=sent.text.strip()
                        )
                        extracted.append(asdict(record))
                        seen_targets.add(target_clean)
                        
        return extracted
