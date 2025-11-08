# app.py
import streamlit as st
import joblib
import re
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download stopwords (only first time)
nltk.download('stopwords')

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# --- Text Cleaning Function (same as in notebook) ---
def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)  # keep letters only
    text = text.lower()                    # lowercase
    text = text.split()                    # tokenize
    text = [ps.stem(word) for word in text if word not in stop_words]  # remove stopwords + stem
    return ' '.join(text)

# --- Load the saved pipeline model ---
model = joblib.load('spam_classifier_nb_pipeline.pkl')

# --- Streamlit UI ---
st.set_page_config(page_title="Spam Detector", page_icon="📧", layout="centered")

st.title("📧 Email / SMS Spam Detector")
st.write("Enter your message below, and the model will tell you whether it's spam or not!")

# --- Text Input ---
user_input = st.text_area("✉️ Type or paste your message here:")

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message to analyze.")
    else:
        # Clean the input text
        cleaned_text = clean_text(user_input)
        
        # Make prediction
        pred = model.predict([cleaned_text])[0]

        # Get spam probability (if model supports predict_proba)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([cleaned_text])[0]
            spam_prob = round(proba[1] * 100, 2)
        else:
            # Some models (like SVM) don't support predict_proba
            spam_prob = 100 if pred == 1 else 0

        # --- Display Result ---
        if pred == 1:
            st.error(f"🚫 SPAM detected! ({spam_prob}% confidence)")
        else:
            st.success(f"✅ Not Spam ({100 - spam_prob}% confidence)")

        # --- Visual Confidence Bar ---
        st.write("### Confidence Level")
        st.progress(int(spam_prob))
        
        # --- Optional: Detailed Score ---
        st.caption(f"Spam Probability: {spam_prob}% | Ham Probability: {round(100 - spam_prob, 2)}%")
