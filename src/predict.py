import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove Twitter mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtags (# but keep the word)
    text = re.sub(r"#", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # Remove extra spaces
    text = text.strip()

    # Tokenize
    words = text.split()

    # Remove stopwords and lemmatize
    cleaned_words = []

    for word in words:

        if word not in stop_words:

            cleaned_words.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned_words)


import joblib

# Load saved model
model = joblib.load("models/model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("models/vectorizer.pkl")

while True:

    print("\n==============================")
    print("Cyberbullying Detection System")
    print("==============================")

    text = input("Enter a comment: ")

    # Convert text into TF-IDF
    cleaned = clean_text(text)
    text_vector = vectorizer.transform([cleaned])

    # Predict
    prediction = model.predict(text_vector)
    if prediction[0] == 1:
        print("\nPrediction: 🚨 Cyberbullying Detected")
    else:
        print("\nPrediction: ✅ Not Cyberbullying")

    again = input("\nTry another comment? (y/n): ")

    if again.lower() != "y":
        break
        