import matplotlib.pyplot as plt

models = ["Logistic Regression", "Naive Bayes"]
accuracy = [87.10, 86.00]

plt.figure(figsize=(6,4))
plt.bar(models, accuracy)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")

plt.savefig("screenshots/model_accuracy.png")

plt.show()