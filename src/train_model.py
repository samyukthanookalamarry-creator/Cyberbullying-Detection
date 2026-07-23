import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_cyberbullying.csv")

print("Dataset Loaded Successfully!\n")
print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())


# Features (Input)
# Remove rows where cleaned_text is missing
data = data.dropna(subset=["cleaned_text"])

# Remove rows where cleaned_text is empty after cleaning
data = data[data["cleaned_text"].str.strip() != ""]

# Features
X = data["cleaned_text"]

# Labels
y = data["label"]


print("\nNumber of Samples:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(max_features=5000)

# Learn vocabulary from training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Apply same vocabulary to testing data
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF Conversion Completed!")
print("Training Matrix Shape:", X_train_tfidf.shape)
print("Testing Matrix Shape:", X_test_tfidf.shape)

print("\nDataset Shape After Cleaning:")
print(data.shape)

# ================================
# Logistic Regression
# ================================

print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

lr_model.fit(X_train_tfidf, y_train)

print("Logistic Regression Training Completed!")

# Predict
lr_predictions = lr_model.predict(X_test_tfidf)

print("\n========== Logistic Regression ==========")

print("Accuracy :", accuracy_score(y_test, lr_predictions))
print("Precision:", precision_score(y_test, lr_predictions))
print("Recall   :", recall_score(y_test, lr_predictions))
print("F1 Score :", f1_score(y_test, lr_predictions))

print("\nConfusion Matrix")

print(confusion_matrix(y_test, lr_predictions))

print("\nClassification Report")

print(classification_report(y_test, lr_predictions))

# =====================================
# Naive Bayes Model
# =====================================

print("\nTraining Naive Bayes...")

nb_model = MultinomialNB()

nb_model.fit(X_train_tfidf, y_train)

print("Naive Bayes Training Completed!")

# Make predictions
nb_predictions = nb_model.predict(X_test_tfidf)

print("\n========== Naive Bayes ==========")

print("Accuracy :", accuracy_score(y_test, nb_predictions))
print("Precision:", precision_score(y_test, nb_predictions))
print("Recall   :", recall_score(y_test, nb_predictions))
print("F1 Score :", f1_score(y_test, nb_predictions))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, nb_predictions))

print("\nClassification Report")
print(classification_report(y_test, nb_predictions))

# =====================================
# Save Best Model
# =====================================

joblib.dump(lr_model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\n====================================")
print("Model saved successfully!")
print("Location : models/model.pkl")
print("Vectorizer saved successfully!")
print("Location : models/vectorizer.pkl")
print("====================================")