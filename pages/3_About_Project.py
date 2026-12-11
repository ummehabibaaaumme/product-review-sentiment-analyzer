import streamlit as st

from utils import (
    data_table,
    feature_cards,
    lead,
    list_cards,
    page_banner,
    process_flow,
    section_title,
    split_bar,
    tech_grid,
)


page_banner(
    "About the Project",
    "An AI-Based System for Customer Review Sentiment Classification.",
    "Project overview",
    "info",
)


# 01 Introduction and problem
section_title("Introduction", "", "01")
intro, problem = st.columns([1.2, 1], gap="large")
with intro:
    lead(
        "What it is",
        "The Product Review Sentiment Analyzer reads a customer review and "
        "decides whether the opinion is positive or negative, using Natural "
        "Language Processing and machine learning.",
    )
with problem:
    lead(
        "The problem",
        "Customer reviews hold valuable information about product quality, but "
        "reading large numbers of them by hand is slow. An automated classifier "
        "can sort that feedback quickly and consistently.",
        alt=True,
    )


# 02 Objectives
section_title("Project objectives", "What the project set out to do.", "02")
feature_cards([
    ("auto_awesome", "Classify automatically", "Label customer reviews without manual reading.", ""),
    ("compare", "Find the opinion", "Separate positive from negative opinions.", ""),
    ("cleaning_services", "Prepare the text", "Apply text preprocessing techniques.", ""),
    ("data_array", "Extract features", "Convert text into numerical features using TF-IDF.", ""),
    ("model_training", "Train and evaluate", "Build and assess classification models.", ""),
    ("web", "Make it usable", "Provide an interactive interface for prediction.", ""),
])


# 03 Dataset
section_title("Dataset", "The Amazon subset of the UCI Sentiment Labelled Sentences dataset.", "03")
left, right = st.columns(2, gap="large")
with left:
    data_table(["Property", "Value"], [
        ("Total reviews", "1,000"),
        ("Positive reviews", "500"),
        ("Negative reviews", "500"),
        ("Review column", "Review text"),
        ("Target column", "Sentiment"),
    ])
with right:
    split_bar("Positive", 500, "Negative", 500)
    st.markdown(
        "[Visit the dataset source]"
        "(https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)"
    )


# 04 Technologies
section_title("Technologies used", "", "04")
tech_grid([
    ("code", "Python", "Core language"),
    ("table_chart", "Pandas", "Data handling"),
    ("calculate", "NumPy", "Numerical work"),
    ("model_training", "Scikit-learn", "Models and metrics"),
    ("data_array", "TF-IDF", "Text features"),
    ("web", "Streamlit", "Web interface"),
])


# 05 Workflow
section_title("Project workflow", "From dataset to prediction.", "05")
process_flow([
    ("Dataset", "Labelled Amazon review sentences."),
    ("Preprocessing", "Clean and prepare the text."),
    ("TF-IDF", "Convert text into features."),
    ("Model training", "Learn from labelled examples."),
    ("Evaluation", "Compare classifiers with metrics."),
    ("Prediction", "Classify new reviews."),
])


# 06 Key features
section_title("Key features", "", "06")
feature_cards([
    ("bolt", "Instant results", "Positive or negative classification in one click.", ""),
    ("percent", "Confidence score", "Every prediction shows a probability and progress bar.", ""),
    ("lightbulb", "Example reviews", "Ready-made samples to try the analyzer quickly.", ""),
    ("contrast", "Light and dark themes", "One switch changes the whole website.", ""),
], columns=4)


# 07 Limitations and future
section_title("Looking ahead", "", "07")
list_cards([
    ("warning", "Limitations", [
        "Binary classification only",
        "No neutral sentiment or emotion detection",
        "No analysis of individual product aspects",
        "Predictions depend on the training data",
    ]),
    ("upgrade", "Future improvements", [
        "Train on a larger and more varied set of reviews",
        "Add a neutral sentiment class",
        "Analyze aspects such as battery, price or build quality",
        "Analyze many reviews from a CSV file",
    ], "next"),
])