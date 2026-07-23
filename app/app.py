import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Load model and vectorizer
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = text.strip()

    words = text.split()

    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(cleaned_words)


# ---------------- UI ---------------- #

# -------------------- UI --------------------

st.set_page_config(
    page_title="Cyberbullying Detection",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ Cyberbullying Detection System")

st.markdown("""
This application uses **Natural Language Processing (NLP)** and **Machine Learning**
to detect whether a social media comment contains cyberbullying.

**Model Used:** Logistic Regression
""")

st.divider()

comment = st.text_area(
    "Enter a social media comment",
    height=150,
    placeholder="Type your comment here..."
)

if st.button("Predict"):

    if comment.strip() == "":
        st.warning("Please enter a comment.")
    else:

        cleaned = clean_text(comment)

        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]

        probability = model.predict_proba(vector)

        confidence = probability.max() * 100

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("🚨 Cyberbullying Detected")
        else:
            st.success("✅ Not Cyberbullying")

        st.write(f"**Confidence:** {confidence:.2f}%")

        st.divider()

        st.write("### Cleaned Text")

        st.code(cleaned)
        
    st.sidebar.title("Project Information")

st.sidebar.write("""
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
""")    
        
        