import streamlit as st

from utils import (
    cta_band,
    feature_cards,
    hero_home,
    load_model_files,
    process_flow,
    section_title,
    stat_cards,
    status_line,
)


hero_home(
    "AI-POWERED CUSTOMER INSIGHTS",
    "Understand Customer Sentiment with AI",
    "Classify product reviews as positive or negative in seconds, using Natural "
    "Language Processing and a trained machine learning model.",
    ("pages/1_Sentiment_Prediction.py", "Analyze Reviews"),
    ("pages/3_About_Project.py", "Explore the Project"),
)

try:
    load_model_files()
    status_line(True, "Application ready. Trained model and TF-IDF vectorizer loaded.")
except Exception as error:
    status_line(False, "The trained model files need attention.")
    st.error(f"Unable to load model files: {error}")


stat_cards([
    ("Total reviews", "1,000", "Amazon subset of the UCI dataset", "dataset"),
    ("Positive reviews", "500", "50% of the dataset", "thumb_up"),
    ("Negative reviews", "500", "50% of the dataset", "thumb_down"),
])


section_title("Features", "What the system does, from raw text to a prediction.", "Capabilities")
feature_cards([
    ("rate_review", "Automated sentiment classification",
     "Labels every review as positive or negative without manual reading.", ""),
    ("data_array", "TF-IDF feature extraction",
     "Turns review text into numerical features the model can learn from.", ""),
    ("model_training", "Machine learning prediction",
     "A trained scikit-learn model makes each prediction, with a confidence score.", ""),
    ("monitoring", "Evaluation and comparison",
     "Multiple algorithms are compared using accuracy, precision, recall and F1-score.", ""),
], columns=4)


section_title("How it works", "Three steps from review to result.", "Workflow")
process_flow([
    ("Enter a product review", "Type or paste any customer review into the analyzer."),
    ("Process with TF-IDF", "The text is converted into weighted numerical features."),
    ("Predict the sentiment", "The model returns positive or negative with its confidence."),
])


cta_band(
    "See it work on a real review",
    "Paste a customer review and get a sentiment prediction in seconds.",
    "pages/1_Sentiment_Prediction.py",
    "Try sentiment analysis",
)