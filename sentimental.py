import streamlit as st
import pandas as pd 
import nltk
import spacy
import re
import fitz
import joblib
import sklearn
model=joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
st.title("Upload A  Resume")
st.write("For Sentimental Analysis")
file=st.file_uploader("Upload A PDF",type=['pdf','docx'])
if file is not None:
    doc=fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    def clean_text(t):
        t = t.lower()
        t = re.sub(r'[^a-zA-Z\s]', '', t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t
    cleaned_text = clean_text(text)
    vectorized_text = tfidf.transform([cleaned_text])
    prediction = model.predict(vectorized_text)[0]
    st.subheader("Prediction Result")
    if prediction == "Positive":
        st.success(f"Positive Behavior Detected In Resume.")
    elif prediction == "Negative":
        st.error(f"Negative Behavior Detected In Resume.")
    else:
        st.warning(f"Neutral Behavior Detected In Resume.")
    with st.expander("Show Extracted Resume Text"):
        st.write(text)

    