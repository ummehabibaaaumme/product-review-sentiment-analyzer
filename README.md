# Product Review Sentiment Analyzer

## An AI-Based System for Customer Review Sentiment Classification

A machine learning-based web application that analyzes product reviews and classifies customer feedback as **Positive** or **Negative** using Natural Language Processing (NLP) and Machine Learning.

## Project Overview

The Product Review Sentiment Analyzer helps users understand customer opinions about products by automatically identifying the sentiment expressed in written reviews.

Users can enter a product review into the web application, and the trained machine learning model predicts whether the review expresses positive or negative sentiment.

The project demonstrates how NLP techniques and machine learning can be used to process and classify real-world text data.

## Objectives

- Prepare and preprocess a labelled product review dataset.
- Apply Natural Language Processing techniques to text data.
- Convert text into numerical features using TF-IDF.
- Train and compare machine learning classification models.
- Evaluate model performance using standard evaluation metrics.
- Develop an interactive web application using Streamlit.
- Provide real-time sentiment predictions for user-entered reviews.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NLP | Text preprocessing and analysis |
| Pandas | Data handling |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and evaluation |
| TF-IDF | Text feature extraction |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web application |

## Dataset

The project uses the **Sentiment Labelled Sentences Dataset** from the UCI Machine Learning Repository, specifically the Amazon product review sentences.

- Total samples: 1,000
- Positive reviews: 500
- Negative reviews: 500
- Positive label: 1
- Negative label: 0

Dataset source: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

## NLP and Machine Learning Approach

The project follows these main steps:

1. **Data Preparation:** Load and inspect the labelled review dataset.
2. **Text Preprocessing:** Prepare review text for machine learning.
3. **Feature Extraction:** Apply TF-IDF (Term Frequency-Inverse Document Frequency) to convert text into numerical features.
4. **Model Training:** Train and compare machine learning classifiers.
5. **Model Evaluation:** Evaluate performance using accuracy, precision, recall, F1-score, and confusion matrix.
6. **Model Selection:** Use the selected trained model for sentiment prediction.
7. **Deployment:** Integrate the trained model into an interactive Streamlit application.

### Machine Learning Models

The project includes the following models for comparison:

- Dummy Classifier (Baseline)
- Multinomial Naive Bayes
- Decision Tree Classifier
- Random Forest Classifier

The selected model for the application is **Multinomial Naive Bayes**.

## Application Features

- Interactive home page.
- Product review sentiment prediction.
- Positive and negative sentiment classification.
- Model information and explanation.
- Project information and overview.
- Input validation for empty reviews.
- Simple and user-friendly interface.

## Project Structure

```text
product-review-sentiment-analyzer/
│
├── app.py
├── utils.py
├── style.css
├── requirements.txt
├── README.md
│
├── pages/
│   ├── 0_Home.py
│   ├── 1_Sentiment_Prediction.py
│   ├── 2_Model_Information.py
│   └── 3_About_Project.py
│
├── models/
│   ├── best_sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
└── notebooks/
    ├── 01_data_exploration_preprocessing.ipynb
    └── 02_machine_learning_evaluation.ipynb
```

*Note: The structure above represents the main project files. Additional files may also be included in the repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/product-review-sentiment-analyzer.git
```

### 2. Navigate to the Project Folder

```bash
cd product-review-sentiment-analyzer
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Open the Product Review Sentiment Analyzer application.
2. Navigate to the Sentiment Prediction page.
3. Enter a product review in the text input area.
4. Click the prediction button.
5. View the predicted sentiment: Positive or Negative.

## Model Evaluation

The machine learning models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Detailed model evaluation results and comparisons are provided in the project's notebooks and evaluation outputs.

## Limitations

- The application currently focuses on positive and negative sentiment.
- Predictions depend on the training dataset and learned vocabulary.
- Misspelled words, slang, sarcasm, and complex expressions may affect prediction accuracy.
- The model may not generalize equally well to every product category.

## Future Improvements

- Add neutral sentiment classification.
- Improve handling of spelling mistakes and slang.
- Expand the dataset with more product reviews.
- Support additional languages.
- Explore advanced NLP models such as deep learning and transformer-based models.

## Team Contributions

The project is developed collaboratively by the team.

- **Data and Model Development:** Dataset preparation, preprocessing, feature extraction, model training, and evaluation.
- **Application Development:** Streamlit interface, model integration, and application functionality.
- **Collaborative Tasks:** Testing, documentation, GitHub management, and project presentation.

## Responsible AI

This application provides automated sentiment predictions based on patterns learned from labelled training data. Predictions should be treated as model estimates rather than guaranteed interpretations of customer opinions.

## Acknowledgements

- UCI Machine Learning Repository for the Sentiment Labelled Sentences Dataset.
- Python and Scikit-learn communities.
- Streamlit for providing the application development framework.

## License and Dataset Attribution

The dataset is provided by the UCI Machine Learning Repository under the Creative Commons Attribution 4.0 International (CC BY 4.0) license. Refer to the original dataset page for details.

---

**Product Review Sentiment Analyzer — An AI-Based System for Customer Review Sentiment Classification.**
