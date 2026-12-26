
import streamlit as st
import pandas as pd
import joblib
import json
import re
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_intelligence_model" / "spam_classifier_pipeline_v3.joblib"
METADATA_PATH = BASE_DIR / "spam_intelligence_model" / "model_metadata_v3.json"

st.set_page_config(
    page_title="Email Spam Intelligence",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PREMIUM BLACK / YELLOW UI
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, #302300 0%, transparent 35%),
        radial-gradient(ellipse at 90% 15%, #211900 0%, transparent 32%),
        #070707;
    color: #f5f5f5;
}

section[data-testid="stSidebar"] {
    background: #101010;
    border-right: 1px solid #383000;
}

section[data-testid="stSidebar"] * {
    color: #eeeeee;
}

.hero {
    background: linear-gradient(120deg, #171300, #111111 65%, #211900);
    border: 1px solid #786000;
    border-radius: 22px;
    padding: 30px 32px;
    margin: 8px 0 25px 0;
    box-shadow: 0 0 35px rgba(255, 193, 7, 0.09);
}

.hero h1 {
    color: #ffd400;
    font-size: clamp(27px, 4vw, 42px);
    font-weight: 900;
    margin: 0;
    letter-spacing: -1.5px;
}

.hero p {
    color: #bdb7a3;
    font-size: 14px;
    margin: 10px 0 0 0;
}

.eyebrow {
    color: #e7bd00;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 10px;
}

.section-title {
    color: #ffd400;
    font-size: 21px;
    font-weight: 800;
    margin: 20px 0 12px 0;
}

.metric-card {
    background: linear-gradient(145deg, #191919, #101010);
    border: 1px solid #4b3d00;
    border-radius: 16px;
    padding: 19px;
    min-height: 112px;
    box-shadow: 0 0 18px rgba(255, 204, 0, 0.055);
}

.metric-label {
    color: #aaa28a;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #ffd400;
    font-size: 27px;
    font-weight: 900;
    margin-top: 8px;
}

.result-spam {
    background: linear-gradient(120deg, #2b0c0c, #171010);
    border: 1px solid #ff4545;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-ham {
    background: linear-gradient(120deg, #102517, #101a12);
    border: 1px solid #31c878;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-spam h2 {
    color: #ff6666;
    font-size: 34px;
    font-weight: 900;
}

.result-ham h2 {
    color: #54e69a;
    font-size: 34px;
    font-weight: 900;
}

.result-sub {
    color: #c9c9c9;
    font-size: 13px;
}

.stTextArea textarea, .stTextInput input {
    background: #151515 !important;
    color: #ffffff !important;
    border: 1px solid #625000 !important;
    border-radius: 12px !important;
}

.stButton > button {
    background: linear-gradient(100deg, #ffd400, #ffae00);
    color: #090909;
    border: none;
    border-radius: 11px;
    font-weight: 900;
    min-height: 45px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    box-shadow: 0 0 22px rgba(255, 204, 0, 0.35);
    border: none;
    color: #000000;
    transform: translateY(-1px);
}

.stDownloadButton > button {
    background: #242000;
    border: 1px solid #ffd400;
    color: #ffd400;
    border-radius: 10px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: #151515;
    border: 1px solid #403500;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #aaa28a;
}

div[data-testid="stMetricValue"] {
    color: #ffd400;
}

hr {
    border-color: #393000;
}

footer {visibility: hidden;}
#MainMenu {visibility: hidden;}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return bundle, metadata

try:
    bundle, metadata = load_model()
    vectorizer = bundle["vectorizer"]
    classifier = bundle["classifier"]
    INPUT_LIMIT = int(bundle.get("input_character_limit", 10000))
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def looks_like_personal_correspondence(text):
    """
    Conservative safety layer: flag clear person-to-person messages for review
    instead of presenting a potentially false SPAM verdict as certain.
    It does not change the V3 model or its decision threshold.
    """
    clean = str(text).strip().lower()
    words = re.findall(r"\b[\w']+\b", clean)

    if len(words) < 7:
        return False

    promotional_or_risky = (
        r"\b(unsubscribe|limited time|act now|click here|claim your|"
        r"winner|congratulations|discount|coupon|special offer|"
        r"verify your account|reset your password|wire transfer|"
        r"bitcoin|crypto investment|earn money|guaranteed profit)\b"
    )
    if re.search(promotional_or_risky, clean):
        return False

    has_link = bool(re.search(r"(https?://|www\.)", clean))
    if has_link:
        return False

    signals = [
        bool(re.search(r"^\s*(hi|hello|hey|dear)\b", clean)),
        bool(re.search(r"\b(thanks|thank you|regards|best regards|sincerely)\b", clean)),
        bool(re.search(
            r"\b(meeting|class|lecture|assignment|professor|"
            r"lunch|tomorrow|see you|joining|schedule|"
            r"let me know|talk soon|catch up|project update)\b", clean
        )),
        len(re.findall(r"\b(i|we|you|your|me|my|our)\b", clean)) >= 2,
        bool(re.search(r"\b(please|could you|would you|looking forward)\b", clean)),
    ]
    return sum(signals) >= 2


def predict_email(email_text):
    text = str(email_text)[:INPUT_LIMIT]
    features = vectorizer.transform([text])
    prediction = int(classifier.predict(features)[0])
    score = float(classifier.decision_function(features)[0])

    label = "SPAM" if prediction == 1 else "HAM"
    review_reason = None

    # Preserve V3's prediction, but avoid an overconfident SPAM verdict for
    # clear personal correspondence. REVIEW is not automatically marked HAM.
    if prediction == 1 and looks_like_personal_correspondence(text):
        label = "REVIEW"
        review_reason = (
            "This message has person-to-person communication signals. "
            "Check it manually before treating it as spam."
        )

    return {
        "prediction": label,
        "score": score,
        "review_reason": review_reason
    }

def extract_email_text(row):
    available = {str(c).lower().strip(): c for c in row.index}

    if "email_text" in available:
        return str(row[available["email_text"]])

    if "text" in available:
        return str(row[available["text"]])

    if "email" in available:
        return str(row[available["email"]])

    subject = str(row[available["subject"]]) if "subject" in available else ""
    message = str(row[available["message"]]) if "message" in available else (
        str(row[available["body"]]) if "body" in available else ""
    )

    return subject + "\n" + message

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## ⚡ EMAIL INTELLIGENCE")
    st.caption("AI-POWERED EMAIL SECURITY")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Overview",
            "✉️ Email Analyzer",
            "📁 Batch Analysis",
            "📊 Model Performance",
            "ℹ️ About"
        ]
    )

    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.success("V3 Model Loaded")
    st.caption("TF-IDF + LinearSVC")
    st.caption("20,000 Features")
    st.caption(f"Input limit: {INPUT_LIMIT:,} characters")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">ARTIFICIAL INTELLIGENCE • EMAIL SECURITY</div>
    <h1>EMAIL SPAM INTELLIGENCE</h1>
    <p>Intelligent email classification powered by Machine Learning.
       Detect suspicious messages and analyze email content.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "🏠 Overview":

    st.markdown('<div class="section-title">SYSTEM OVERVIEW</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        (c1, "TEST ACCURACY", f"{metadata['test_accuracy']*100:.3f}%"),
        (c2, "SPAM PRECISION", f"{metadata['test_spam_precision']*100:.2f}%"),
        (c3, "SPAM RECALL", f"{metadata['test_spam_recall']*100:.2f}%"),
        (c4, "TRAINING RECORDS", f"{metadata['training_records']:,}")
    ]

    for col, label, value in cards:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown('<div class="section-title">WHAT CAN THE SYSTEM DO?</div>',
                unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        st.markdown("### ✉️ Single Email Analysis")
        st.write("Submit an email message and receive an instant Spam or Ham classification.")

        st.markdown("### 📁 Batch Email Analysis")
        st.write("Upload a CSV file to classify multiple emails and download the results.")

    with b:
        st.markdown("### 🧠 Machine Learning")
        st.write("Uses TF-IDF text features and a Linear Support Vector Classifier.")

        st.markdown("### 📊 Model Evaluation")
        st.write("Explore independent test-set metrics and the confusion matrix.")

    st.info(
        "Important: The displayed decision score is a classifier margin, "
        "not a probability or confidence percentage. Clear person-to-person "
        "messages that V3 flags as Spam are marked NEEDS REVIEW rather than "
        "being presented as a definite spam verdict. Always review suspicious emails."
    )

# --------------------------------------------------
# SINGLE EMAIL ANALYZER
# --------------------------------------------------

elif page == "✉️ Email Analyzer":

    st.markdown('<div class="section-title">SINGLE EMAIL ANALYZER</div>',
                unsafe_allow_html=True)

    st.write("Paste an email message below to analyze its content.")

    email_text = st.text_area(
        "EMAIL CONTENT",
        height=260,
        placeholder="Paste the email subject and body here..."
    )

    if st.button("⚡ ANALYZE EMAIL", use_container_width=True):

        if not email_text.strip():
            st.warning("Please enter an email before analysis.")
        else:
            result = predict_email(email_text)

            st.markdown("")
            if result["prediction"] == "SPAM":
                st.markdown(
                    '<div class="result-spam"><div class="result-sub">'
                    'CLASSIFICATION RESULT</div><h2>⚠ SPAM DETECTED</h2>'
                    '<div class="result-sub">V3 classified this message as suspicious.</div></div>',
                    unsafe_allow_html=True
                )
            elif result["prediction"] == "REVIEW":
                st.markdown(
                    '<div style="background:linear-gradient(120deg,#2b2108,#17140d);'
                    'border:1px solid #e7bd00;border-radius:18px;padding:25px;text-align:center;">'
                    '<div class="result-sub">CLASSIFICATION RESULT</div>'
                    '<h2 style="color:#ffd400;font-size:34px;font-weight:900;">◉ NEEDS REVIEW</h2>'
                    '<div class="result-sub">Personal-message signals detected. Verify manually before marking as spam.</div>'
                    '</div>',
                    unsafe_allow_html=True
                )
                st.warning(result["review_reason"])
            else:
                st.markdown(
                    '<div class="result-ham"><div class="result-sub">'
                    'CLASSIFICATION RESULT</div><h2>✓ HAM / LEGITIMATE</h2>'
                    '<div class="result-sub">This message was classified as legitimate.</div></div>',
                    unsafe_allow_html=True
                )

            st.markdown("")
            col1, col2 = st.columns(2)
            col1.metric("Decision Score", f"{result['score']:.4f}")
            col2.metric("Characters Analyzed", f"{min(len(email_text), INPUT_LIMIT):,}")

            if len(email_text) > INPUT_LIMIT:
                st.warning(f"Only the first {INPUT_LIMIT:,} characters were analyzed.")

            st.caption(
                "A positive decision score indicates Spam under the default "
                "zero threshold; a negative score indicates Ham. This is not a probability."
            )

# --------------------------------------------------
# BATCH ANALYSIS
# --------------------------------------------------

elif page == "📁 Batch Analysis":

    st.markdown('<div class="section-title">BATCH EMAIL ANALYSIS</div>',
                unsafe_allow_html=True)

    st.write(
        "Upload a CSV containing an email text column, or subject and message columns."
    )

    uploaded_file = st.file_uploader("UPLOAD EMAIL CSV", type=["csv"])

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            if df.empty:
                st.warning("The uploaded CSV is empty.")
            else:
                st.write("**Uploaded data preview**")
                st.dataframe(df.head(5), use_container_width=True)

                if st.button("⚡ CLASSIFY ALL EMAILS", use_container_width=True):

                    results = []
                    progress = st.progress(0)
                    status = st.empty()

                    for i, (_, row) in enumerate(df.iterrows()):
                        email = extract_email_text(row)

                        if not email.strip() or email.strip().lower() == "nan":
                            results.append({
                                "Prediction": "EMPTY",
                                "Decision Score": None
                            })
                        else:
                            result = predict_email(email)
                            results.append({
                                "Prediction": result["prediction"],
                                "Decision Score": round(result["score"], 5)
                            })

                        progress.progress((i + 1) / len(df))
                        status.write(f"Analyzed {i+1:,} / {len(df):,} emails")

                    result_df = pd.concat(
                        [df.reset_index(drop=True), pd.DataFrame(results)],
                        axis=1
                    )

                    st.session_state["batch_results"] = result_df

                    status.success("Batch analysis completed.")

        except Exception as e:
            st.error(f"Could not process this CSV: {e}")

    if "batch_results" in st.session_state:
        result_df = st.session_state["batch_results"]

        st.markdown('<div class="section-title">ANALYSIS RESULTS</div>',
                    unsafe_allow_html=True)

        total = len(result_df)
        spam_count = int((result_df["Prediction"] == "SPAM").sum())
        ham_count = int((result_df["Prediction"] == "HAM").sum())
        review_count = int((result_df["Prediction"] == "REVIEW").sum())
        empty_count = int((result_df["Prediction"] == "EMPTY").sum())

        x1, x2, x3, x4, x5 = st.columns(5)
        x1.metric("TOTAL EMAILS", f"{total:,}")
        x2.metric("SPAM", f"{spam_count:,}")
        x3.metric("HAM", f"{ham_count:,}")
        x4.metric("REVIEW", f"{review_count:,}")
        x5.metric("EMPTY", f"{empty_count:,}")

        st.dataframe(result_df, use_container_width=True, height=380)

        csv_data = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇ DOWNLOAD ANALYSIS CSV",
            data=csv_data,
            file_name="email_spam_analysis_results.csv",
            mime="text/csv",
            use_container_width=True
        )

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "📊 Model Performance":

    st.markdown('<div class="section-title">V3 MODEL PERFORMANCE</div>',
                unsafe_allow_html=True)

    st.write("Independent held-out test-set evaluation.")

    metrics = [
        ("Accuracy", metadata["test_accuracy"]),
        ("Spam Precision", metadata["test_spam_precision"]),
        ("Spam Recall", metadata["test_spam_recall"]),
        ("Spam F1 Score", metadata["test_spam_f1"])
    ]

    cols = st.columns(4)

    for col, (name, value) in zip(cols, metrics):
        col.metric(name, f"{value*100:.3f}%")

    st.markdown('<div class="section-title">CONFUSION MATRIX</div>',
                unsafe_allow_html=True)

    cm = metadata["confusion_matrix"]

    matrix = pd.DataFrame(
        cm,
        index=["Actual Ham", "Actual Spam"],
        columns=["Predicted Ham", "Predicted Spam"]
    )

    st.dataframe(matrix, use_container_width=True)

    a, b = st.columns(2)

    with a:
        st.metric("Correct Predictions", f"{cm[0][0] + cm[1][1]:,}")
        st.metric("False Positives", f"{cm[0][1]:,}")

    with b:
        st.metric("False Negatives", f"{cm[1][0]:,}")
        st.metric("Test Records", f"{metadata['test_records']:,}")

    st.markdown('<div class="section-title">MODEL DETAILS</div>',
                unsafe_allow_html=True)

    details = {
        "Version": metadata["model_version"],
        "Model": metadata["model_type"],
        "Class Weight": metadata["class_weight"],
        "Training Records": metadata["training_records"],
        "Validation Records": metadata["validation_records"],
        "Test Records": metadata["test_records"],
        "Input Limit": f"{INPUT_LIMIT:,} characters",
        "Vectorizer Features": f"{len(vectorizer.vocabulary_):,}"
    }

    st.dataframe(
        pd.DataFrame(list(details.items()), columns=["Property", "Value"]),
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "These metrics come from a random held-out split of the available dataset. "
        "They do not guarantee the same performance on emails from entirely new sources. "
        "The model can misclassify legitimate messages."
    )

# --------------------------------------------------
# ABOUT
# --------------------------------------------------

elif page == "ℹ️ About":

    st.markdown('<div class="section-title">ABOUT THE PROJECT</div>',
                unsafe_allow_html=True)

    st.markdown("### EMAIL SPAM INTELLIGENCE SYSTEM")

    st.write(
        "An AI-powered email classification application developed using "
        "Natural Language Processing and supervised Machine Learning."
    )

    st.markdown("### TECHNOLOGY STACK")
    st.write(
        "- Python\n"
        "- Scikit-learn\n"
        "- TF-IDF Vectorization\n"
        "- LinearSVC\n"
        "- Streamlit\n"
        "- Pandas and Joblib"
    )

    st.markdown("### CLASSIFICATION")
    st.write(
        "**Spam:** Emails classified as suspicious or unwanted.\n\n"
        "**Ham:** Emails classified as legitimate."
    )

    st.markdown("### MODEL INFORMATION")
    st.write("Version: V3")
    st.write("Model type: TF-IDF + LinearSVC")
    st.write(f"Test accuracy: {metadata['test_accuracy']*100:.3f}%")

    st.caption(
        "This application is an educational machine-learning demonstration. "
        "It is not a replacement for professional email security systems."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#827b65;font-size:11px;'>"
    "EMAIL SPAM INTELLIGENCE • POWERED BY MACHINE LEARNING • MODEL V3"
    "</div>",
    unsafe_allow_html=True
)
