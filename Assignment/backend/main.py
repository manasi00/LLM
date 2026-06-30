import sys
import os
from fastapi import FastAPI
from pydantic import BaseModel

# Add assignment 1.1 and 1.2 folders to the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '1.1_NLP_preprocessing_basics')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '1.2_Word_embeddings_and_visualization')))

import nlp_basics
import embeddings

app = FastAPI(title="NLP & Word Embeddings API", version="1.0")

class TextRequest(BaseModel):
    text: str

class WordRequest(BaseModel):
    word: str

@app.get("/")
def read_root():
    return {"message": "LLM Assignment API"}

@app.post("/api/preprocess")
def preprocess_text(request: TextRequest):
    return nlp_basics.process_text(request.text)

@app.get("/api/lemmatization-stemming-compare")
def compare_lemma_stem():
    return nlp_basics.get_comparison_examples()

@app.get("/api/embeddings/all")
def get_all_embeddings():
    return embeddings.get_all_embeddings()

@app.post("/api/embeddings")
def get_embedding(request: WordRequest):
    emb = embeddings.get_word_embedding(request.word)
    if emb is None:
        return {"error": "Word not found in vocabulary."}
        
    neighbors = embeddings.get_nearest_neighbors(request.word)
    return {
        "word": request.word,
        "embedding": emb,
        "nearest_neighbors": neighbors
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
