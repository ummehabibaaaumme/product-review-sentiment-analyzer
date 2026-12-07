import html
import re
from pathlib import Path

import joblib
import streamlit as st


# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"


# Load trained model and vectorizer
@st.cache_resource
def load_model_files():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Vectorizer file not found: {VECTORIZER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


# Same text-cleaning process used during training
def clean_text(text):
    text = str(text)
    text = html.unescape(text)
    text = text.lower()

    contractions = {
        "can't": "can not",
        "cannot": "can not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "won't": "will not",
        "wouldn't": "would not",
        "couldn't": "could not",
        "shouldn't": "should not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not"
    }

    for contraction, expanded in contractions.items():
        text = re.sub(
            r"\b" + re.escape(contraction) + r"\b",
            expanded,
            text
        )

    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Streamlit page configuration
st.set_page_config(
    page_title="Product Review Sentiment Analyzer",
    page_icon="⭐",
    layout="centered"
)


# Application interface
st.title("Product Review Sentiment Analyzer")

st.write(
    "Enter a product review below to predict whether "
    "the sentiment is positive or negative."
)


# Load model files
try:
    model, vectorizer = load_model_files()
    st.success("Trained model and TF-IDF vectorizer loaded successfully!")

except Exception as error:
    st.error(f"Unable to load model files: {error}")
    st.stop()


# Review input
review = st.text_area(
    "Enter your product review:",
    placeholder="Example: This product is excellent and works perfectly!"
)


# Prediction
if st.button("Analyze Sentiment"):

    if not review.strip():
        st.warning("Please enter a product review.")

    else:
        cleaned_review = clean_text(review)

        if not cleaned_review:
            st.warning("Please enter a valid review containing text.")

        else:
            review_vector = vectorizer.transform([cleaned_review])

            prediction = int(model.predict(review_vector)[0])

            if prediction == 1:
                st.success("Predicted Sentiment: Positive 😊")
            else:
                st.error("Predicted Sentiment: Negative ☹️")

            st.write("Original Review:", review)