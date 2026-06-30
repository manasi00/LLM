from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import numpy as np

# A small custom corpus
corpus = [
    "Machine learning is fascinating.",
    "Artificial intelligence creates smarter computers.",
    "Data science involves machine learning and statistics.",
    "Deep learning is a subset of machine learning.",
    "Natural language processing is a key AI field.",
    "Word embeddings represent text as vectors.",
    "Computers use algorithms to parse data.",
    "Data is the new oil in the modern era.",
    "Language models are trained on vast text corpora.",
    "TF-IDF gives importance to unique words."
]

vectorizer = TfidfVectorizer(stop_words='english')
# Get term-document matrix as TF-IDF
tfidf_matrix = vectorizer.fit_transform(corpus)
feature_names = vectorizer.get_feature_names_out()
dense_matrix = tfidf_matrix.todense()

# In TF-IDF, rows = docs, cols = words. 
# Word vector is representation across documents. So transpose.
word_vectors = np.asarray(dense_matrix.T)

# Reduce dimensionality for visualization using PCA to 2D
pca = PCA(n_components=2)
reduced_vectors = pca.fit_transform(word_vectors)

def get_word_embedding(word: str):
    """Returns the 2D projected embedding for a single word."""
    word = word.lower()
    if word in feature_names:
        idx = list(feature_names).index(word)
        return {
            "word": word,
            "x": float(reduced_vectors[idx][0]),
            "y": float(reduced_vectors[idx][1])
        }
    return None

def get_all_embeddings():
    """Returns 2D embeddings for all words in the vocabulary."""
    results = []
    for i, word in enumerate(feature_names):
        results.append({
            "word": word,
            "x": float(reduced_vectors[i][0]),
            "y": float(reduced_vectors[i][1])
        })
    return results

def get_nearest_neighbors(word: str, k: int = 5):
    """Computes nearest neighbors using cosine similarity on unreduced vectors."""
    word = word.lower()
    if word not in feature_names:
        return []
        
    idx = list(feature_names).index(word)
    target_vec = word_vectors[idx]
    
    norms = np.linalg.norm(word_vectors, axis=1)
    target_norm = norms[idx]
    
    similarities = []
    for i, vec in enumerate(word_vectors):
        if i == idx:
            continue
        sim = np.dot(target_vec, vec) / (target_norm * norms[i] + 1e-10)
        similarities.append((feature_names[i], float(sim)))
        
    # Sort descending
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return [{"word": w, "similarity": s} for w, s in similarities[:k]]
