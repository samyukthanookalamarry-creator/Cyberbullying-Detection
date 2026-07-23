import pandas as pd

try:
    from src.utils import DATASET_DIR, clean_text
except ImportError:  # pragma: no cover - direct script execution fallback
    from utils import DATASET_DIR, clean_text

# Load dataset
data = pd.read_csv(DATASET_DIR / "cyberbullying_tweets.csv")

print("Dataset loaded successfully!")
print(data.head())

# Convert labels to binary
data["label"] = data["cyberbullying_type"].apply(
    lambda x: 0 if x == "not_cyberbullying" else 1
)

print("\nCyberbullying Type Distribution:")
print(data['cyberbullying_type'].value_counts())

print("\nNew Labels (Binary):")
print(data["label"].value_counts())
print(f"\nLabel 0 (Not Cyberbullying): {(data['label']==0).sum()}")
print(f"Label 1 (Cyberbullying): {(data['label']==1).sum()}")


# Clean all tweets
print("\nCleaning dataset... Please wait.")

data["cleaned_text"] = data["tweet_text"].apply(clean_text)

print("Cleaning completed!")

print("\nOriginal vs Cleaned:\n")

print(data[["tweet_text", "cleaned_text"]].head(10))

# Save cleaned dataset
data.to_csv(DATASET_DIR / "cleaned_cyberbullying.csv", index=False)

print("\nCleaned dataset saved successfully!")