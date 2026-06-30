import spacy
from nltk.stem import PorterStemmer

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except ModuleNotFoundError:
    raise RuntimeError("spaCy is not installed.")
except OSError:
    raise RuntimeError("spaCy model 'en_core_web_sm' is not installed. Please run `python -m spacy download en_core_web_sm`.")

stemmer = PorterStemmer()

def process_text(text: str):
    """
    Applies tokenization, lemmatization, stemming, POS tagging, and NER.
    """
    doc = nlp(text)
    
    tokens = [token.text for token in doc]
    lemmas = [token.lemma_ for token in doc]
    stems = [stemmer.stem(t) for t in tokens]
    
    pos_tags = [(token.text, token.pos_, token.tag_) for token in doc]
    ents = [(ent.text, ent.label_) for ent in doc.ents]
    
    return {
        "tokens": tokens,
        "lemmas": lemmas,
        "stems": stems,
        "pos_tags": pos_tags,
        "ner": ents
    }

def get_comparison_examples():
    """
    Compares lemmatization and stemming with at least 10 examples.
    """
    words = [
        "running", "geese", "better", "caring", "flies", 
        "matrices", "agreed", "unhappiness", "historical", "studying"
    ]
    
    results = []
    for w in words:
        doc = nlp(w)
        spacy_lemma = doc[0].lemma_
        stem = stemmer.stem(w)
        
        results.append({
            "word": w,
            "lemma": spacy_lemma,
            "stem": stem
        })
        
    return results
