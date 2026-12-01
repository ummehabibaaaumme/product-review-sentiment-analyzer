# product-review-sentiment-analyzer
An AI-based application that uses Natural Language Processing (NLP) and machine learning to classify Amazon product reviews as positive or negative. Built with Python, Scikit-learn, TF-IDF and Streamlit.
# Product Review Sentiment Analyzer

## Project Overview
The Product Review Sentiment Analyzer is an AI-based project that classifies customer product reviews into positive and negative sentiment categories using Natural Language Processing and Machine Learning.

## Project Objectives
- Analyze customer product reviews.
- Process review text using NLP techniques.
- Convert text into numerical features using TF-IDF.
- Train and evaluate machine learning classification models.
- Develop a user-friendly Streamlit application for sentiment prediction.

## Dataset
The project uses the Amazon subset of the Sentiment Labelled Sentences Dataset from the UCI Machine Learning Repository.

- Total reviews: 1,000
- Positive reviews: 500
- Negative reviews: 500
- Input column: `review`
- Target column: `sentiment`
- Positive label: `1`
- Negative label: `0`

**Dataset source:** https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

## Technologies
- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Matplotlib
- Seaborn
- Streamlit
- GitHub

## Repository Structure
- `notebooks/` – Dataset exploration and analysis notebooks.
- `data/processed/` – Prepared dataset files.
- `docs/` – Project and dataset documentation.
- `project-preparation/` – Application design, workflow and testing plan.

## Current Development Status
**Week 11 – Dataset Exploration and Project Preparation**

Completed:
- Google Colab setup.
- Dataset download and extraction.
- Amazon subset loading.
- Dataset inspection and validation.
- Sentiment distribution analysis.
- Dataset visualization.
- CSV export and verification.

Next:
- Text preprocessing.
- Exploratory data analysis.
- TF-IDF feature extraction.
- Machine learning model training and comparison.
- Streamlit application development.

## Team Members
- Umm E Habiba – Team Lead
- Areeba – Team Member

## Application
The planned application will allow users to enter a product review and receive a positive or negative sentiment prediction. The Streamlit interface and model integration will be developed in a later project stage.
