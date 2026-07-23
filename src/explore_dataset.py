import pandas as pd

# Load dataset
data = pd.read_csv("dataset/cyberbullying_tweets.csv")

# Display dataset information
print("Dataset Shape:")
print(data.shape)

print("\nColumns:")
print(data.columns)

print("\nUnique Labels:")
print(data["cyberbullying_type"].unique())

print("\nLabel Counts:")
print(data["cyberbullying_type"].value_counts())