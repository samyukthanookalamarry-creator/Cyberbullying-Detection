# 🛡️ Cyberbullying Detection on Social Media Using Natural Language Processing and Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)

![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-orange?logo=scikitlearn)

![NLTK](https://img.shields.io/badge/NLTK-NLP-green)

![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red?logo=streamlit)

![License](https://img.shields.io/badge/License-Academic-lightgrey)

## 📌 Project Overview

The **Cyberbullying Detection System** is a Natural Language Processing (NLP) and Machine Learning application that identifies whether a social media comment contains cyberbullying content. The system preprocesses text, extracts features using TF-IDF, and classifies comments using machine learning algorithms.

This project was developed as part of a **Master's Degree** project to demonstrate the application of NLP techniques for detecting harmful online content.

---

## 🎯 Objectives

- Detect cyberbullying comments from social media text.
- Apply Natural Language Processing techniques for text preprocessing.
- Compare the performance of Logistic Regression and Naïve Bayes classifiers.
- Develop a user-friendly web application using Streamlit.
- Evaluate the model using standard machine learning metrics.

---

## 🚀 Features

- Text preprocessing using NLTK
- Stopword removal
- Lemmatization
- TF-IDF feature extraction
- Logistic Regression classifier
- Naïve Bayes classifier
- Model performance evaluation
- Streamlit web application
- Real-time cyberbullying prediction

---

## 🛠 Technologies Used

- Python 3.x
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit
- Joblib
- Matplotlib

---

## 📂 Project Structure

```
Cyberbullying-Detection/
│
├── app/
│   └── app.py
│
├── dataset/
│   ├── cyberbullying_tweets.csv
│   └── cleaned_cyberbullying.csv
│
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── screenshots/
│   ├── main_application_page.png
│   ├── Cyberbullying_Detected.png
│   ├── Not_Cyberbullying.png
│   └── model_accuracy.png
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   └── visualize_results.py
│
├── README.md
├── requirements.txt
└── main.py
```

---

## 📊 Machine Learning Workflow

1. Load the dataset
2. Perform text preprocessing
   - Convert to lowercase
   - Remove URLs
   - Remove mentions
   - Remove punctuation
   - Remove stopwords
   - Lemmatization
3. Convert text into numerical features using TF-IDF
4. Split dataset into training and testing sets
5. Train Logistic Regression and Naïve Bayes models
6. Evaluate model performance
7. Save the trained model
8. Deploy using Streamlit

---

## 📈 Model Performance

The project compares two machine learning algorithms:

| Model               | Accuracy   |
| ------------------- | ---------- |
| Logistic Regression | **87.10%** |
| Naïve Bayes         | **86.00%** |

Logistic Regression achieved the best overall performance and was selected for deployment.

---

## 📸 Application Screenshots

### Main Application

![Main Application](screenshots/main_application_page.png)

### Cyberbullying Prediction

![Cyberbullying Detected](screenshots/Cyberbullying_Detected.png)

### Not Cyberbullying Prediction

![Not Cyberbullying](screenshots/Not_Cyberbullying.png)

### Model Accuracy Comparison

![Model Accuracy](screenshots/model_accuracy.png)

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/samyukthanookalamarry-creator/Cyberbullying-Detection.git
```

Move into the project directory:

```bash
cd Cyberbullying-Detection
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Launch the Streamlit application:

```bash
streamlit run app/app.py
```

The application will open in your browser at:

```
http://localhost:8501
```

---

## 🧪 Dataset

The project uses the **Cyberbullying Tweets Dataset**, which contains labeled social media comments categorized into different types of cyberbullying and non-cyberbullying.

---

## 📚 Future Improvements

- Improve classification accuracy using deep learning models (LSTM, BERT)
- Support multilingual cyberbullying detection
- Perform emotion and sentiment analysis
- Integrate social media APIs for real-time monitoring
- Deploy the application to a cloud platform

---

## 👨‍💻 Author

**Samyuktha Nookalamarry**

Master's Project

---

## 📄 License

This project is developed for educational and academic purposes.
