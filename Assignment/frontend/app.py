import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import os

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="LLM Assignment - Chapter 1", layout="wide")

st.sidebar.title("Assignments")
page = st.sidebar.radio("Select an Assignment", ["Assignment 1.1: NLP Basics", "Assignment 1.2: Word Embeddings"])

if page == "Assignment 1.1: NLP Basics":
    st.title("Assignment 1.1: NLP Preprocessing Basics")
    st.markdown("Demo of tokenization, lemmatization, stemming, POS tagging, and NER.")

    text_input = st.text_area("Enter text to process:", "Hi, I am Manasi Acharya. I am presenting my LLM assignment.")
    
    if st.button("Process Text"):
        with st.spinner("Processing..."):
            response = requests.post(f"{API_BASE_URL}/api/preprocess", json={"text": text_input})
            if response.status_code == 200:
                data = response.json()
                
                st.subheader("Tokens, Lemmas, and Stems")
                df = pd.DataFrame({
                    "Token": data["tokens"],
                    "Lemma": data["lemmas"],
                    "Stem": data["stems"]
                })
                st.dataframe(df, use_container_width=True)
                
                st.subheader("POS Tagging")
                pos_df = pd.DataFrame(data["pos_tags"], columns=["Token", "POS", "Tag"])
                st.dataframe(pos_df, use_container_width=True)
                
                st.subheader("Named Entity Recognition (NER)")
                if data["ner"]:
                    ner_df = pd.DataFrame(data["ner"], columns=["Entity", "Label"])
                    st.dataframe(ner_df, use_container_width=True)
                else:
                    st.info("No named entities found.")
            else:
                st.error("Error connecting to backend.")
                
    st.divider()
    st.subheader("Lemmatization vs. Stemming Comparison")
    st.markdown("Comparing lemmatization and stemming on 10 specific examples. Lemmatization uses linguistic context to find the base word (e.g., 'better' -> 'well/good'), whereas stemming normally just chops off suffixes (e.g., 'running' -> 'run').")
    
    if st.button("Show Comparison"):
        with st.spinner("Fetching..."):
            res = requests.get(f"{API_BASE_URL}/api/lemmatization-stemming-compare")
            if res.status_code == 200:
                comp_data = res.json()
                comp_df = pd.DataFrame(comp_data)
                st.table(comp_df)
            else:
                st.error("Error fetching comparison.")

elif page == "Assignment 1.2: Word Embeddings":
    st.title("Assignment 1.2: Word Embeddings & Visualization")
    st.markdown("TF-IDF based embeddings reduced to 2D using PCA. Here we visualize the custom mini-corpus.")
    
    st.subheader("Analyze a Word")
    word_input = st.text_input("Enter a word from the corpus (e.g., 'machine', 'learning', 'data'):")
    if st.button("Find Embedding & Neighbors"):
        if word_input.strip() == "":
            st.warning("Please enter a word.")
        else:
            with st.spinner("Analyzing..."):
                resp = requests.post(f"{API_BASE_URL}/api/embeddings", json={"word": word_input})
                if resp.status_code == 200:
                    data = resp.json()
                    if "error" in data:
                        st.error(data["error"])
                    else:
                        emb = data["embedding"]
                        st.write(f"**Embedding Coordinates (PCA 2D):** x={emb['x']:.3f}, y={emb['y']:.3f}")
                        
                        st.write("**Top 5 Nearest Neighbors (Cosine Similarity on Original Space):**")
                        neighbors = data["nearest_neighbors"]
                        if neighbors:
                            for idx, neighbor in enumerate(neighbors):
                                st.write(f"{idx+1}. **{neighbor['word']}** (Similarity: {neighbor['similarity']:.4f})")
                        else:
                            st.info("No neighbors found (word could be isolated).")
                else:
                    st.error("Error talking to backend.")
                    
    st.subheader("2D Visualization of custom corpus vocabulary")
    with st.spinner("Loading scatter plot..."):
        try:
            res = requests.get(f"{API_BASE_URL}/api/embeddings/all")
            if res.status_code == 200:
                all_embs = res.json()
                if all_embs:
                    df = pd.DataFrame(all_embs)
                    # Use Plotly for interactive scatter
                    fig = px.scatter(df, x="x", y="y", text="word", title="PCA of Word Embeddings (TF-IDF)")
                    fig.update_traces(textposition='top center')
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("No embeddings returned.")
        except Exception as e:
            st.error(f"Failed to load scatter plot. Is backend running? {e}")
            
    st.subheader("Embeddings")
    with st.spinner("Loading embeddings..."):
        try:
            res = requests.get(f"{API_BASE_URL}/api/embeddings/all")
            if res.status_code == 200:
                all_embs = res.json()
                if all_embs:
                    emb_df = pd.DataFrame(all_embs)
                    st.dataframe(emb_df, use_container_width=True)
                else:
                    st.warning("No embeddings returned.")
        except Exception as e:
            st.error(f"Failed to load embeddings. Is backend running? {e}")


