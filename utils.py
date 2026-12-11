
from html import escape
from pathlib import Path
import re
from difflib import get_close_matches

import joblib
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"


# ---------- Website navigation ----------

PAGES = [
    ("pages/0_Home.py", "Home", ""),
    ("pages/1_Sentiment_Prediction.py", "Sentiment Analysis", "sentiment-analysis"),
    ("pages/2_Model_Information.py", "Model Information", "model-information"),
    ("pages/3_About_Project.py", "About Project", "about-project"),
]


THEMES = {
    "dark": {
        "scheme": "dark",
        "background": "#171717",
        "card-bg": "#222222",
        "surface-2": "#2B2B2B",
        "primary-text": "#FFFFFF",
        "muted-text": "#A8A8A8",
        "border-color": "#353535",
        "hero-bg": "#1E1E1E",
        "input-bg": "#1B1B1B",
        "positive": "#20A46B",
        "positive-bg": "#15291F",
        "negative": "#DC5555",
        "negative-bg": "#2D1C1C",
        "shadow": "0 10px 30px rgba(0, 0, 0, 0.35)",
    },
    "light": {
        "scheme": "light",
        "background": "#FFFFFF",
        "card-bg": "#F7F7F7",
        "surface-2": "#EEEEEE",
        "primary-text": "#171717",
        "muted-text": "#5F5F5F",
        "border-color": "#E3E3E3",
        "hero-bg": "#FBF8EE",
        "input-bg": "#FFFFFF",
        "positive": "#20A46B",
        "positive-bg": "#EAF7F1",
        "negative": "#DC5555",
        "negative-bg": "#FCEEEE",
        "shadow": "0 10px 30px rgba(23, 23, 23, 0.08)",
    },
}


# ---------- Website shell ----------

def build_pages():
    """Create pages for Streamlit navigation. Home is the default page."""
    pages = []

    for path, label, slug in PAGES:
        if slug:
            pages.append(
                st.Page(path, title=label, url_path=slug)
            )
        else:
            pages.append(
                st.Page(path, title=label, default=True)
            )

    return pages


def _save_theme():
    st.session_state.dark_mode = st.session_state._dark_toggle


def apply_custom_style(current):
    """Apply website theme and display the header."""

    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True

    theme = THEMES[
        "dark" if st.session_state.dark_mode else "light"
    ]

    variables = "".join(
        f"--{name}: {value};"
        for name, value in theme.items()
        if name != "scheme"
    )

    css_path = BASE_DIR / "style.css"

    css = (
        css_path.read_text(encoding="utf-8")
        if css_path.exists()
        else ""
    )

    st.html(
        f"<style>:root {{ color-scheme: {theme['scheme']}; "
        f"{variables} }}\n{css}</style>"
    )

    site_header(getattr(current, "url_path", ""))


def _icon(name):
    return (
        f'<span class="icon" aria-hidden="true">'
        f'{escape(name)}</span>'
    )


def _brand():
    return (
        f'<div class="brand">'
        f'<div class="brand-mark">{_icon("insights")}</div>'
        f'<div class="brand-name">Review Analytics</div>'
        f'</div>'
    )


def site_header(current_slug=""):
    """Display the top navigation bar and theme switch."""

    with st.container(key="site_header"):

        columns = st.columns(
            [3, 1, 1, 1, 1, 1],
            vertical_alignment="center"
        )

        with columns[0]:
            st.html(_brand())

        for column, (path, label, slug) in zip(
            columns[1:5], PAGES
        ):
            with column:
                if slug == (current_slug or ""):
                    with st.container(key="nav_active"):
                        st.page_link(path, label=label)
                else:
                    st.page_link(path, label=label)

        with columns[5]:
            st.session_state._dark_toggle = (
                st.session_state.dark_mode
            )

            with st.container(key="theme_toggle"):
                st.toggle(
                    "Dark mode",
                    key="_dark_toggle",
                    on_change=_save_theme
                )


def site_footer():
    """Display the shared website footer."""

    with st.container(key="site_footer"):

        about, links, tech = st.columns(
            [2.2, 1, 1.4],
            gap="large"
        )

        with about:
            st.html(
                _brand()
                + '<p class="footer-text">'
                "An AI-based system that classifies customer "
                "product reviews as positive or negative."
                "</p>"
            )

        with links:
            st.html(
                '<div class="footer-heading">Pages</div>'
            )

            for path, label, _ in PAGES:
                st.page_link(path, label=label)

        with tech:
            st.html(
                '<div class="footer-heading">Built with</div>'
                '<p class="footer-text">'
                "Python, scikit-learn, TF-IDF, Natural Language "
                "Processing and Streamlit."
                "</p>"
            )

        st.html(
            '<div class="copyright">&copy; 2026 Review Analytics. '
            "Product Review Sentiment Analyzer, an AI-Based System "
            "for Customer Review Sentiment Classification."
            "</div>"
        )


# ---------- Page building blocks ----------

HERO_ART = """
<div class="art" aria-hidden="true">
  <div class="art-head">
    <div>
      <span class="art-line l1"></span>
      <span class="art-line l2"></span>
    </div>
    <span class="art-badge">AI</span>
  </div>

  <div class="art-row">
    <i class="pos"></i>
    <b>Positive</b>
    <span class="art-bar">
      <span class="pos" style="width:74%"></span>
    </span>
  </div>

  <div class="art-row">
    <i class="neg"></i>
    <b>Negative</b>
    <span class="art-bar">
      <span class="neg" style="width:38%"></span>
    </span>
  </div>

  <div class="art-chart">
    <span style="height:34%"></span>
    <span style="height:52%"></span>
    <span style="height:44%"></span>
    <span style="height:68%"></span>
    <span style="height:58%"></span>
    <span style="height:80%"></span>
    <span style="height:70%"></span>
    <span style="height:92%"></span>
    <span style="height:64%"></span>
  </div>
</div>
"""


def hero_home(eyebrow, title, subtitle, primary, secondary):
    """Display the homepage hero section."""

    with st.container(key="hero"):

        left, right = st.columns(
            [1.15, 1],
            gap="large",
            vertical_alignment="center"
        )

        with left:

            st.html(
                f'<div class="eyebrow">{escape(eyebrow)}</div>'
                f"<h1>{escape(title)}</h1>"
                f"<p>{escape(subtitle)}</p>"
            )

            first, second, _ = st.columns([1.3, 1.2, 0.15])

            with first:
                with st.container(key="cta_primary"):
                    st.page_link(
                        primary[0],
                        label=primary[1],
                        icon=":material/arrow_forward:"
                    )

            with second:
                with st.container(key="cta_secondary"):
                    st.page_link(
                        secondary[0],
                        label=secondary[1]
                    )

        with right:
            st.html(HERO_ART)


def cta_band(title, text, path, label):
    """Display a closing call-to-action section."""

    with st.container(key="cta_band"):

        left, right = st.columns(
            [2.2, 1],
            vertical_alignment="center",
            gap="large"
        )

        with left:
            st.html(
                f"<h2>{escape(title)}</h2>"
                f"<p>{escape(text)}</p>"
            )

        with right:
            st.page_link(
                path,
                label=label,
                icon=":material/arrow_forward:"
            )


def page_banner(title, subtitle="", eyebrow="", icon=""):
    """Display an inner page heading."""

    top = (
        f'<div class="eyebrow">{escape(eyebrow)}</div>'
        if eyebrow else ""
    )

    sub = (
        f"<p>{escape(subtitle)}</p>"
        if subtitle else ""
    )

    badge = (
        f'<div class="banner-icon">{_icon(icon)}</div>'
        if icon else ""
    )

    st.html(
        f'<div class="banner">'
        f'<div class="banner-copy">'
        f'{top}<h1>{escape(title)}</h1>{sub}'
        f'</div>{badge}</div>'
    )


def section_title(title, subtitle="", eyebrow=""):

    top = (
        f'<div class="eyebrow">{escape(eyebrow)}</div>'
        if eyebrow else ""
    )

    sub = (
        f"<p>{escape(subtitle)}</p>"
        if subtitle else ""
    )

    st.html(
        f'<div class="section">'
        f'{top}<h2>{escape(title)}</h2>{sub}'
        f'</div>'
    )


def stat_cards(items):
    """Display statistics cards."""

    cards = ""

    for item in items:

        label, value, note = item[:3]

        icon = (
            f'<span class="stat-icon">{_icon(item[3])}</span>'
            if len(item) > 3 else ""
        )

        cards += (
            f'<div class="stat">{icon}'
            f'<div class="stat-label">{escape(str(label))}</div>'
            f'<div class="stat-value">{escape(str(value))}</div>'
            f'<div class="stat-note">{escape(str(note))}</div>'
            f'</div>'
        )

    st.html(f'<div class="stat-grid">{cards}</div>')


def feature_cards(items, columns=3):
    """Display feature cards."""

    cards = "".join(
        f'<div class="feature">{_icon(icon)}'
        f'<h3>{escape(title)}</h3>'
        f'<p>{escape(text)}</p>'
        + (f'<span class="tag">{escape(tag)}</span>' if tag else "")
        + "</div>"
        for icon, title, text, tag in items
    )

    st.html(
        f'<div class="feature-grid cols-{int(columns)}">'
        f'{cards}</div>'
    )


def list_cards(items, columns=2):
    """Display cards containing bullet lists."""

    cards = ""

    for item in items:

        icon, title, points = item[:3]
        variant = f" {item[3]}" if len(item) > 3 else ""

        cards += (
            f'<div class="feature{variant}">'
            f'{_icon(icon)}<h3>{escape(title)}</h3><ul>'
            + "".join(
                f"<li>{escape(point)}</li>"
                for point in points
            )
            + "</ul></div>"
        )

    st.html(
        f'<div class="feature-grid cols-{int(columns)}">'
        f'{cards}</div>'
    )


def tech_grid(items):
    """Display technology cards."""

    cells = "".join(
        f'<div class="tech">{_icon(icon)}'
        f'<div><strong>{escape(name)}</strong>'
        f'<span>{escape(text)}</span></div></div>'
        for icon, name, text in items
    )

    st.html(f'<div class="tech-grid">{cells}</div>')


def process_flow(steps):
    """Display connected workflow steps."""

    items = "".join(
        f'<div class="flow-step">'
        f'<span class="step-number">{number}</span>'
        f'<strong>{escape(title)}</strong>'
        f'<p>{escape(text)}</p></div>'
        for number, (title, text) in enumerate(steps, start=1)
    )

    st.html(
        f'<div class="flow cols-{len(steps)}">'
        f'{items}</div>'
    )


def lead(label, text, alt=False):
    """Display a large editorial paragraph."""

    st.html(
        f'<div class="lead{" alt" if alt else ""}">'
        f'<div class="lead-label">{escape(label)}</div>'
        f'<p>{escape(text)}</p></div>'
    )


def data_table(headers, rows):

    head = "".join(
        f"<th>{escape(str(h))}</th>"
        for h in headers
    )

    body = "".join(
        "<tr>"
        + "".join(
            f"<td>{escape(str(c))}</td>"
            for c in row
        )
        + "</tr>"
        for row in rows
    )

    st.html(
        f'<div class="table-wrap">'
        f'<table class="data-table">'
        f'<thead><tr>{head}</tr></thead>'
        f'<tbody>{body}</tbody></table></div>'
    )


def bar_rows(rows):
    """Display horizontal data bars."""

    html = "".join(
        f'<div class="bar-row">'
        f'<span>{escape(str(label))}</span>'
        f'<div class="bar {tone}">'
        f'<div style="width:{max(0.0, min(1.0, fraction)):.1%}"></div>'
        f'</div>'
        f'<span>{escape(str(text))}</span></div>'
        for label, fraction, text, tone in rows
    )

    st.html(f'<div class="bars">{html}</div>')


def split_bar(first_label, first_value, second_label, second_value):
    """Display a two-part positive/negative proportion bar."""

    total = (first_value + second_value) or 1
    a = first_value / total

    st.html(
        '<div class="split-card"><div class="split">'
        f'<span class="pos" style="width:{a:.1%}"></span>'
        f'<span class="neg" style="width:{1 - a:.1%}"></span>'
        '</div><div class="split-legend">'
        f'<span><i class="pos"></i>{escape(first_label)} '
        f'<strong>{first_value:,}</strong></span>'
        f'<span><i class="neg"></i>{escape(second_label)} '
        f'<strong>{second_value:,}</strong></span>'
        '</div></div>'
    )


def confusion_matrix(tn, fp, fn, tp):
    """Display confusion matrix values."""

    cells = [
        ("Actual Negative, predicted Negative", tn),
        ("Actual Negative, predicted Positive", fp),
        ("Actual Positive, predicted Negative", fn),
        ("Actual Positive, predicted Positive", tp),
    ]

    st.html(
        '<div class="matrix">'
        + "".join(
            f"<div><strong>{int(n)}</strong>{escape(label)}</div>"
            for label, n in cells
        )
        + "</div>"
    )


def status_line(ready, text):

    state = "ready" if ready else "problem"

    st.html(
        f'<div class="status {state}">'
        f'<span></span>{escape(text)}</div>'
    )


def empty_panel(icon, title, text):

    st.html(
        f'<div class="empty">{_icon(icon)}'
        f'<strong>{escape(title)}</strong>'
        f'<p>{escape(text)}</p></div>'
    )


def result_panel(sentiment, confidence, review=""):
    """Display sentiment prediction and confidence."""

    tone = {
        "Positive": "positive",
        "Negative": "negative"
    }.get(sentiment, "neutral")

    face = {
        "positive": "sentiment_satisfied",
        "negative": "sentiment_dissatisfied",
    }.get(tone, "sentiment_neutral")

    meter = (
        '<div class="result-note">'
        'Confidence score is not available.</div>'
    )

    if confidence > 0:

        percent = f"{min(confidence, 100):.1f}%"

        meter = (
            f'<div class="result-score">'
            f'<strong>{percent}</strong>'
            f'<span>confidence</span></div>'
            f'<div class="result-track">'
            f'<div style="width:{percent}"></div></div>'
        )

    quote = (
        f'<div class="result-review">'
        f'<span>Analyzed review</span>{escape(review)}</div>'
        if review else ""
    )

    st.html(
        f'<div class="result {tone}" role="status">'
        '<div class="result-caption">Predicted sentiment</div>'
        f'<div class="result-label">{_icon(face)}'
        f'{escape(sentiment)}</div>{meter}{quote}</div>'
    )


def top_terms(model, vectorizer, count=8):
    """Return important positive and negative model terms."""

    try:

        names = vectorizer.get_feature_names_out()

        if (
            hasattr(model, "feature_log_prob_")
            and len(model.classes_) == 2
        ):

            classes = list(model.classes_)

            if 1 in classes and 0 in classes:

                gap = (
                    model.feature_log_prob_[classes.index(1)]
                    - model.feature_log_prob_[classes.index(0)]
                )

                order = gap.argsort()

                positive = [
                    (names[i], float(gap[i]))
                    for i in order[::-1][:count]
                ]

                negative = [
                    (names[i], float(-gap[i]))
                    for i in order[:count]
                ]

                return positive, negative

        if hasattr(model, "feature_importances_"):

            weights = model.feature_importances_
            order = weights.argsort()[::-1][:count]

            return [
                (names[i], float(weights[i]))
                for i in order
            ], None

    except Exception:
        return None

    return None


# ---------- Machine Learning Model ----------

@st.cache_resource
def load_model_files():
    """Load the saved model and TF-IDF vectorizer."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Vectorizer file not found: {VECTORIZER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


# ---------- Spelling Correction ----------

def correct_review_spelling(review, vectorizer, cutoff=0.82):
    """
    Correct likely spelling mistakes using the trained TF-IDF vocabulary.

    This is a lightweight correction method, not a complete spell-checker.
    """

    try:

        features = vectorizer.get_feature_names_out()

        vocabulary = {
            part.lower()
            for feature in features
            for part in str(feature).split()
            if part.isalpha() and len(part) >= 4
        }

    except Exception:
        return review, []

    corrections = []

    def replace_word(match):

        word = match.group(0)
        lower_word = word.lower()

        # Do not change short words or known vocabulary words.
        if len(lower_word) < 4 or lower_word in vocabulary:
            return word

        # Find similar words from the model vocabulary.
        candidates = [
            w for w in vocabulary
            if abs(len(w) - len(lower_word)) <= 2
        ]

        matches = get_close_matches(
            lower_word,
            candidates,
            n=1,
            cutoff=cutoff
        )

        if not matches:
            return word

        corrected = matches[0]

        # Preserve the original capitalization.
        if word.isupper():
            corrected = corrected.upper()
        elif word[:1].isupper():
            corrected = corrected.capitalize()

        if corrected.lower() != lower_word:
            corrections.append((word, corrected))

        return corrected

    corrected_review = re.sub(
        r"[A-Za-z]+",
        replace_word,
        review
    )

    return corrected_review, corrections


# ---------- Sentiment Prediction ----------

def predict_sentiment(review, model, vectorizer):
    """Predict positive or negative sentiment."""

    transformed_review = vectorizer.transform([review])

    prediction = model.predict(transformed_review)[0]

    if prediction == 1:
        sentiment = "Positive"

    elif prediction == 0:
        sentiment = "Negative"

    else:
        sentiment = str(prediction)

    confidence = 0.0

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            transformed_review
        )[0]

        classes = list(model.classes_)

        if prediction in classes:

            confidence = float(
                probabilities[classes.index(prediction)]
            ) * 100

    return sentiment, confidence
