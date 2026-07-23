import joblib
import streamlit as st

try:
    from src.utils import MODELS_DIR, clean_text
except ImportError:  # pragma: no cover - direct script execution fallback
    from utils import MODELS_DIR, clean_text


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "model.pkl")
    vectorizer = joblib.load(MODELS_DIR / "vectorizer.pkl")
    return model, vectorizer


st.set_page_config(page_title="Cyberbullying Detection", page_icon="🛡️", layout="centered")

st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(135deg, #0f172a, #1d4ed8);
        padding: 1.3rem 1.4rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 { margin-bottom: 0.2rem; }
    .hero p { margin: 0; opacity: 0.95; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🛡️ Cyberbullying Detection</h1>
        <p>Enter a social media comment and the model will classify it as safe or potentially harmful.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption("Model: Logistic Regression with TF-IDF features")

if not (MODELS_DIR / "model.pkl").exists() or not (MODELS_DIR / "vectorizer.pkl").exists():
    st.error("The trained model files were not found. Please run the training script first.")
    st.stop()

model, vectorizer = load_artifacts()

left_col, right_col = st.columns([2, 1], gap="large")

with left_col:
    comment = st.text_area(
        "Enter a social media comment",
        height=160,
        placeholder="Type a comment here to test the classifier...",
    )

    if st.button("Predict", use_container_width=True):
        if comment.strip() == "":
            st.warning("Please enter a comment before predicting.")
        else:
            cleaned = clean_text(comment)
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)[0]
            probability = model.predict_proba(vector)[0]
            
            # Get confidence for the predicted class
            confidence = probability[prediction] * 100
            
            # Use stricter threshold for cyberbullying flagging
            is_cyberbullying = prediction == 1 and confidence > 70

            st.subheader("Prediction Result")
            if is_cyberbullying:
                st.error("🚨 Cyberbullying Detected")
            else:
                st.success("✅ Not Cyberbullying")

            st.metric("Confidence", f"{confidence:.1f}%")
            
            # Show class probabilities for transparency
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Safe", f"{probability[0]*100:.1f}%")
            with col2:
                st.metric("Harmful", f"{probability[1]*100:.1f}%")
            
            st.caption("Cleaned text")
            st.code(cleaned)

with right_col:
    st.info("Tip: short comments work well. Try examples like 'you are stupid' or 'nice post today'.")
    st.divider()
    st.sidebar.title("Project Information")
    st.sidebar.write(
        """
        ### Cyberbullying Detection

        **Course**
        Master's Project

        **Technology**

        - Python
        - Scikit-learn
        - TF-IDF
        - Streamlit
        - NLTK

        **Model**

        Logistic Regression
        """
    )
