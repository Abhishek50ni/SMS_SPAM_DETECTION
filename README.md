# 📩 SMS Spam Detection using Machine Learning

## 📌 Overview

This project is a Machine Learning-based **SMS Spam Detection System** that classifies text messages as **Spam** or **Not Spam (Ham)** using Natural Language Processing (NLP) techniques and the **Extra Trees Classifier**.

The application is deployed using **Streamlit**, allowing users to enter an SMS and instantly receive a prediction.

---

# 🚀 Features

* SMS Spam Classification
* Text Preprocessing using NLTK
* Tokenization
* Stopword Removal
* Stemming
* TF-IDF Vectorization
* Interactive Streamlit Interface
* Prediction Confidence
* Real-time SMS Classification

---

# 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* NLTK
* Streamlit
* Pickle

---

# 📂 Dataset

**SMS Spam Collection Dataset**

* Total Messages: **5,572**
* Classes:

  * Ham (Not Spam)
  * Spam

---

# 🧠 Machine Learning Pipeline

```
Raw SMS
    │
    ▼
Text Preprocessing
    │
    ▼
TF-IDF Vectorization
    │
    ▼
Extra Trees Classifier
    │
    ▼
Spam / Ham Prediction
```

---

# 📖 Text Preprocessing

The following preprocessing steps are applied before prediction:

* Convert text to lowercase
* Tokenization
* Remove special characters
* Remove stopwords
* Remove punctuation
* Apply Porter Stemming

---

# 🤖 Models Evaluated

The following machine learning algorithms were compared:

* Logistic Regression
* K-Nearest Neighbors (KNN)
* Naive Bayes
* Decision Tree
* Random Forest
* Support Vector Classifier (SVC)
* AdaBoost
* Bagging Classifier
* Gradient Boosting
* Extra Trees Classifier
* XGBoost

---

# 📊 Model Performance

| Model                      | Accuracy   | Precision  |
| -------------------------- | ---------- | ---------- |
| **Extra Trees Classifier** | **97.78%** | **99.15%** |
| SVC                        | 97.29%     | 97.41%     |
| XGBoost                    | 97.20%     | 95.04%     |
| Random Forest              | 97.00%     | 99.08%     |
| AdaBoost                   | 96.23%     | 95.41%     |
| Naive Bayes                | 95.94%     | 100.00%    |
| Logistic Regression        | 95.16%     | 94.00%     |
| Decision Tree              | 93.52%     | 83.81%     |
| KNN                        | 90.04%     | 100.00%    |

After comparing multiple algorithms, the **Extra Trees Classifier** was selected because it achieved the best overall balance between **Accuracy** and **Precision**.

---

# 📁 Project Structure

```
sms_spam_detection/
│
├── app.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
├── spam.csv
└── sms_spam_detection.ipynb
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Abhishek50ni/sms-spam-detection.git
```

Move to the project folder

```bash
cd sms-spam-detection
```

Install the required libraries

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

# 📱 Example Predictions

### Spam SMS

```
Congratulations!

You have won ₹50,000.

Claim your reward now.
```

Prediction:

```
🚨 Spam
```

---

### Ham SMS

```
Hey, are we meeting at 7 PM today?
```

Prediction:

```
✅ Not Spam
```

---

# 📚 Machine Learning Concepts Used

* Natural Language Processing (NLP)
* Tokenization
* Stopword Removal
* Stemming
* TF-IDF Vectorization
* Text Classification
* Model Evaluation
* Accuracy
* Precision
* Confusion Matrix
* Hyperparameter Tuning

---

# 🔮 Future Improvements

* Recall & F1-score comparison dashboard
* SMS history
* Batch SMS prediction
* Model comparison dashboard
* Deep Learning (LSTM/BERT)
* Cloud Deployment

---

# 👨‍💻 Author

**Abhishek Soni**

B.Tech, Metallurgical and Materials Engineering

Indian Institute of Technology Ropar

GitHub: **https://github.com/Abhishek50ni**

---

⭐ If you found this project useful, consider giving the repository a star.
