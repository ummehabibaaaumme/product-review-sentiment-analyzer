
import streamlit as st
from html import escape

from utils import (
    correct_review_spelling,
    empty_panel,
    feature_cards,
    load_model_files,
    page_banner,
    predict_sentiment,
    result_panel,
    section_title,
)


# ---------- Example Reviews ----------

EXAMPLES = {
    "positive": (
        "The sound quality is excellent and "
        "the battery easily lasts all day."
    ),

    "negative": (
        "The charger stopped working after two days. "
        "A complete waste of money."
    ),
}


def use_example(kind):
    """Load an example review into the input box."""

    st.session_state.review_text = EXAMPLES[kind]

    # Clear any previous prediction.
    st.session_state.pop("analysis", None)


# ---------- Sentiment Analysis Page ----------

def render():

    page_banner(
        "Sentiment Analysis",
        "Paste a customer review and the trained model will "
        "classify the opinion as positive or negative.",
        "Prediction",
        "rate_review",
    )

    # Load trained model and vectorizer.
    try:

        model, vectorizer = load_model_files()

    except Exception as error:

        st.error(
            f"Unable to load model files: {error}"
        )

        return

    # Two-column layout.
    input_column, result_column = st.columns(
        [1.15, 1],
        gap="large"
    )

    # ---------- Review Input ----------

    with input_column:

        with st.container(key="input_panel"):

            review = st.text_area(
                "Customer review",
                key="review_text",
                height=260,
                placeholder="Type or paste a product review in English",
                help=(
                    "Minor spelling mistakes may be corrected "
                    "using the model vocabulary."
                ),
            )

            analyze = st.button(
                "Analyze Sentiment",
                type="primary",
                icon=":material/insights:"
            )

    # ---------- Analyze Review ----------

    if analyze:

        original_text = review.strip()

        if not original_text:

            st.session_state.pop("analysis", None)

            with input_column:
                st.warning(
                    "Enter a review before analyzing."
                )

        else:

            try:

                # Correct possible spelling mistakes.
                corrected_text, corrections = (
                    correct_review_spelling(
                        original_text,
                        vectorizer
                    )
                )

                # Predict using corrected review.
                sentiment, confidence = predict_sentiment(
                    corrected_text,
                    model,
                    vectorizer
                )

                # Save prediction in session state.
                st.session_state.analysis = {
                    "review": original_text,
                    "corrected_review": corrected_text,
                    "corrections": corrections,
                    "sentiment": sentiment,
                    "confidence": confidence,
                    "known_words": vectorizer.transform(
                        [corrected_text]
                    ).nnz,
                }

            except Exception as error:

                st.session_state.pop("analysis", None)

                with input_column:
                    st.error(
                        f"Prediction failed: {error}"
                    )

    # ---------- Display Prediction ----------

    analysis = st.session_state.get("analysis")

    with result_column:

        # Only show a result belonging to the current review.
        if analysis and analysis["review"] == review.strip():

            result_panel(
                analysis["sentiment"],
                analysis["confidence"],
                analysis["review"],
            )

            # Show spelling corrections if applied.
            if analysis["corrections"]:

                correction_text = ", ".join(
                    f"{wrong} → {right}"
                    for wrong, right in analysis["corrections"]
                )

                st.info(
                    "Possible spelling correction applied: "
                    f"{correction_text}. "
                    "The model analyzed the corrected text: "
                    f'“{analysis["corrected_review"]}”'
                )

            # Warn if the model does not recognize any words.
            if analysis["known_words"] == 0:

                st.warning(
                    "The model does not recognize any words "
                    "in this review, so this result may be unreliable."
                )

        else:

            empty_panel(
                "query_stats",
                "Your result will appear here",
                "Enter a review, then select Analyze Sentiment.",
            )

    # ---------- Example Reviews ----------

    section_title(
        "Try an example",
        "Load a sample review, then analyze it.",
        "Examples"
    )

    for column, (kind, label) in zip(
        st.columns(2, gap="medium"),
        (
            ("positive", "Positive example"),
            ("negative", "Negative example"),
        ),
    ):

        with column:

            with st.container(key=f"example_{kind}"):

                st.html(
                    f'<span class="sent-tag {kind}">{label}</span>'
                    f'<p class="example-text">'
                    f'{escape(EXAMPLES[kind])}</p>'
                )

                st.button(
                    "Use this example",
                    key=f"use_{kind}",
                    on_click=use_example,
                    args=(kind,),
                )

    # ---------- Model Limitations ----------

    section_title(
        "Model limitations",
        "",
        "Good to know"
    )

    feature_cards([
        (
            "school",
            "Small training set",
            "The model learned from 1,000 short Amazon review sentences.",
            "",
        ),

        (
            "psychology_alt",
            "Hard cases",
            "Sarcasm, mixed opinions, negation and unfamiliar topics can be misread.",
            "",
        ),

        (
            "percent",
            "Confidence is an estimate",
            "The score is the model's estimated probability, not a guarantee of correctness.",
            "",
        ),
    ])


# ---------- Run Page ----------

render()
