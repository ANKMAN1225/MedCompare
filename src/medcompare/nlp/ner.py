import spacy
from typing import List, Dict, Any

class BiomedicalNER:
    """
    Named Entity Recognition using a pretrained scispacy biomedical model.
    """
    def __init__(self, model_name: str = "en_core_sci_sm"):
        """
        Initialize the NER component with the specified scispacy model.
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            raise RuntimeError(
                f"Model '{model_name}' not found. Please install it using:\n"
                f"pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/{model_name}-0.5.1.tar.gz"
            )

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract biomedical entities from the given text.
        
        Returns a list of dictionaries with entity text, label, start, and end character indices.
        """
        if not text or not isinstance(text, str):
            return []

        doc = self.nlp(text)
        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })
        
        return entities
