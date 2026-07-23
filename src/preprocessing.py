import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("omw-1.4")

# Load dataset
data = pd.read_csv("dataset/cyberbullying_tweets.csv")

print("Dataset loaded successfully!")
print(data.head())

# Convert labels to binary
data["label"] = data["cyberbullying_type"].apply(
    lambda x: 0 if x == "not_cyberbullying" else 1
)

print("\nNew Labels:")
print(data[["cyberbullying_type", "label"]].head(10))

print("\nLabel Counts:")
print(data["label"].value_counts())

# Initialize NLP tools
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

# Clean all tweets
print("\nCleaning dataset... Please wait.")

data["cleaned_text"] = data["tweet_text"].apply(clean_text)

print("Cleaning completed!")

print("\nOriginal vs Cleaned:\n")

print(data[["tweet_text", "cleaned_text"]].head(10))

# Save cleaned dataset
data.to_csv("dataset/cleaned_cyberbullying.csv", index=False)

print("\nCleaned dataset saved successfully!")