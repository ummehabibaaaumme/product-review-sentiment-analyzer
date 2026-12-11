import streamlit as st

from utils import (
    bar_rows,
    confusion_matrix,
    data_table,
    empty_panel,
    feature_cards,
    lead,
    load_model_files,
    page_banner,
    process_flow,
    section_title,
    split_bar,
    stat_cards,
    top_terms,
)


# Real scores from the training notebook belong here. While this is empty,
# the page says that results are not available.
# Format (scores from 0 to 1; matrix rows are actual Negative, actual Positive):
# "Model name": {"accuracy": .., "precision": .., "recall": .., "f1": ..,
#                "confusion_matrix": [[.., ..], [.., ..]]}
EVALUATION_RESULTS = {}

METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"),
           ("recall", "Recall"), ("f1", "F1-score")]

ALGORITHMS = {
    "MultinomialNB": (
        "functions",
        "Multinomial Naive Bayes",
        "Learns how strongly each word points to each class. Fast and well suited to text.",
    ),
    "DecisionTreeClassifier": (
        "account_tree",
        "Decision Tree",
        "Splits reviews with yes or no tests on word features. Easy to follow, can overfit.",
    ),
    "RandomForestClassifier": (
        "forest",
        "Random Forest",
        "Combines the votes of many trees, which is usually more stable than one tree.",
    ),
}


def render():
    page_banner(
        "Model Information",
        "How the sentiment model was built: the data, the features, the algorithms "
        "and how it is evaluated.",
        "Machine learning",
        "monitoring",
    )

    model = vectorizer = model_type = None
    try:
        model, vectorizer = load_model_files()
        model_type = type(model).__name__
    except Exception as error:
        st.error(f"Unable to load model information: {error}")

    # ---------- Selected model ----------
    if model_type:
        name = ALGORITHMS.get(model_type, ("", model_type, ""))[1]
        description = ALGORITHMS.get(model_type, ("", "", ""))[2]
        vocabulary = getattr(vectorizer, "vocabulary_", None)

        stat_cards([
            ("Selected model", name, model_type, "verified"),
            ("Vocabulary features",
             f"{len(vocabulary):,}" if vocabulary is not None else "Not available",
             type(vectorizer).__name__, "text_fields"),
            ("Sentiment classes", len(getattr(model, "classes_", [])),
             "Positive and Negative", "category"),
            ("Algorithms compared", 3, "Naive Bayes, Tree, Forest", "compare_arrows"),
        ])

        section_title("Selected model", "", "Used for every prediction")
        left, right = st.columns([1, 1.1], gap="large")
        with left:
            lead(name, description or "This model is loaded from models/best_sentiment_model.pkl.")
        with right:
            params = model.get_params() if hasattr(model, "get_params") else {}
            if params:
                data_table(
                    ["Setting", "Value"],
                    [(k, "None" if v is None else v) for k, v in list(params.items())[:8]],
                )

    # ---------- Dataset and preprocessing ----------
    section_title("Dataset overview", "", "Data")
    left, right = st.columns(2, gap="large")
    with left:
        data_table(["Property", "Value"], [
            ("Source", "UCI Sentiment Labelled Sentences (Amazon)"),
            ("Total reviews", "1,000"),
            ("Review column", "Review text"),
            ("Target column", "Sentiment"),
        ])
    with right:
        split_bar("Positive", 500, "Negative", 500)

    section_title("Data preprocessing", "From raw reviews to a prediction.", "Pipeline")
    process_flow([
        ("Data collection", "Amazon reviews from the UCI dataset."),
        ("Text preprocessing", "Reviews are cleaned and prepared for learning."),
        ("TF-IDF extraction", "Text becomes numerical features."),
        ("Training", "Several algorithms learn from the labelled reviews."),
        ("Evaluation", "Classifiers are compared with classification metrics."),
    ])

    # ---------- TF-IDF ----------
    section_title(
        "TF-IDF feature extraction",
        "A word gets more weight when it is frequent in one review but uncommon in the others.",
        "Features",
    )
    if vectorizer is not None and hasattr(vectorizer, "get_params"):
        params = vectorizer.get_params()
        settings = [
            ("Lowercase text", "lowercase"),
            ("Stop words", "stop_words"),
            ("N-gram range", "ngram_range"),
            ("Maximum features", "max_features"),
            ("Minimum document frequency", "min_df"),
            ("Maximum document frequency", "max_df"),
        ]
        rows = []
        for label, key in settings:
            if key not in params:
                continue
            value = params[key]
            if isinstance(value, bool):
                value = "Yes" if value else "No"
            elif value is None:
                value = "None"
            elif isinstance(value, (list, set, frozenset)):
                value = f"Custom list of {len(value)} words"
            rows.append((label, value))
        data_table(["Setting in your vectorizer", "Value"], rows)

    # ---------- Algorithms ----------
    section_title("Algorithms used", "Three supervised classifiers were considered.", "Models")
    feature_cards([
        (icon, title, text, "In use" if key == model_type else "")
        for key, (icon, title, text) in ALGORITHMS.items()
    ])

    # ---------- What the model learned (read from the real model) ----------
    terms = top_terms(model, vectorizer) if model is not None else None
    if terms:
        first, second = terms
        section_title(
            "What the model learned",
            "The words that influence the loaded model the most, read from its own weights.",
            "Insight",
        )
        if second is not None:
            left, right = st.columns(2, gap="large")
            with left:
                st.caption("Words that point toward Positive")
                top = max(w for _, w in first) or 1
                bar_rows([(word, w / top, f"{w:.2f}", "pos") for word, w in first])
            with right:
                st.caption("Words that point toward Negative")
                top = max(w for _, w in second) or 1
                bar_rows([(word, w / top, f"{w:.2f}", "neg") for word, w in second])
        else:
            st.caption("Most influential words")
            top = max(w for _, w in first) or 1
            bar_rows([(word, w / top, f"{w:.3f}", "") for word, w in first])

    # ---------- Evaluation ----------
    section_title("Evaluation metrics", "The four measures used to judge the classifiers.", "Results")
    feature_cards([
        ("check_circle", "Accuracy", "Share of all reviews classified correctly.", ""),
        ("target", "Precision", "Share of predicted positives that really are positive.", ""),
        ("search", "Recall", "Share of actual positives that the model finds.", ""),
        ("balance", "F1-score", "Balances precision and recall in one score.", ""),
    ], columns=4)

    if not EVALUATION_RESULTS:
        st.html('<div style="height:0.5rem"></div>')
        empty_panel(
            "bar_chart",
            "Evaluation scores are not available yet",
            "No saved results have been added to this page, so no scores or charts are shown.",
        )
    else:
        section_title("Model comparison", "", "Comparison")
        data_table(
            ["Model"] + [label for _, label in METRICS],
            [
                [name] + [f"{scores[key]:.1%}" for key, _ in METRICS]
                for name, scores in EVALUATION_RESULTS.items()
            ],
        )

        metric = st.selectbox("Compare models by", [label for _, label in METRICS])
        key = next(k for k, label in METRICS if label == metric)
        bar_rows([
            (name, scores[key], f"{scores[key]:.1%}", "")
            for name, scores in EVALUATION_RESULTS.items()
        ])

        with_matrix = [n for n, s in EVALUATION_RESULTS.items() if "confusion_matrix" in s]
        if with_matrix:
            section_title("Confusion matrix", "", "Errors")
            chosen = st.selectbox("Model", with_matrix)
            (tn, fp), (fn, tp) = EVALUATION_RESULTS[chosen]["confusion_matrix"]
            confusion_matrix(tn, fp, fn, tp)


render()