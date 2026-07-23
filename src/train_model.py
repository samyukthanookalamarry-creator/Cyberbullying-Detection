import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
try:
    from src.utils import DATASET_DIR, MODELS_DIR, SCREENSHOTS_DIR
except ImportError:  # pragma: no cover - direct script execution fallback
    from utils import DATASET_DIR, MODELS_DIR, SCREENSHOTS_DIR

# Load cleaned dataset
data = pd.read_csv(DATASET_DIR / "cleaned_cyberbullying.csv")

print("Dataset Loaded Successfully!\n")
print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())


# Features (Input)
# Remove rows where cleaned_text is missing
# Keep only rows with usable text and a valid label
cleaned_data = data.dropna(subset=["cleaned_text", "label"]).copy()
cleaned_data = cleaned_data[cleaned_data["cleaned_text"].astype(str).str.strip() != ""]

# Features
X = cleaned_data["cleaned_text"]

# Labels
y = cleaned_data["label"]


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

# Create TF-IDF vectorizer with bigrams for better context
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),  # Use unigrams and bigrams
    min_df=2,  # Ignore terms that appear in less than 2 documents
    max_df=0.95,  # Ignore very common terms
)

# Learn vocabulary from training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Apply same vocabulary to testing data
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF Conversion Completed!")
print("Training Matrix Shape:", X_train_tfidf.shape)
print("Testing Matrix Shape:", X_test_tfidf.shape)

print("\nDataset Shape After Cleaning:")
print(cleaned_data.shape)

# ================================
# Logistic Regression
# ================================

print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
    C=1.0,  # Regularization strength
)

lr_model.fit(X_train_tfidf, y_train)

print("Logistic Regression Training Completed!")

# Predict
lr_predictions = lr_model.predict(X_test_tfidf)

print("\n========== Logistic Regression ==========")

print("Accuracy :", accuracy_score(y_test, lr_predictions))
print("Precision:", precision_score(y_test, lr_predictions, zero_division=0))
print("Recall   :", recall_score(y_test, lr_predictions, zero_division=0))
print("F1 Score :", f1_score(y_test, lr_predictions, zero_division=0))

cm = confusion_matrix(y_test, lr_predictions)

print("\nConfusion Matrix")

print(cm)

print("\nClassification Report")

print(classification_report(y_test, lr_predictions, zero_division=0))



# Display confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-Bullying", "Bullying"]
)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
plt.savefig(SCREENSHOTS_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# =====================================
# Save Model
# =====================================

MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(lr_model, MODELS_DIR / "model.pkl")
joblib.dump(vectorizer, MODELS_DIR / "vectorizer.pkl")

print("\n====================================")
print("Model saved successfully!")
print(f"Location : {MODELS_DIR / 'model.pkl'}")
print("Vectorizer saved successfully!")
print(f"Location : {MODELS_DIR / 'vectorizer.pkl'}")
print("====================================")