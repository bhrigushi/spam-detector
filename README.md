# Spam Email Detector 🚨
A Django web app that uses Machine Learning (Naive Bayes + TF-IDF) to classify messages as spam or not spam.

## Tech Stack
- Python, Django
- scikit-learn (Naive Bayes, TF-IDF Vectorizer)
- HTML, CSS, JavaScript

## Setup & Run

### 1. Install dependencies
```
pip install -r requirements.txt
```

### 2. Train the model (only once)
```
python detector/ml/train_model.py
```

### 3. Run the server
```
python manage.py runserver
```

### 4. Open in browser
```
http://127.0.0.1:8000
```

## How it works
1. User inputs a message or email text
2. Text is vectorized using TF-IDF (Term Frequency-Inverse Document Frequency)
3. Naive Bayes classifier predicts: **Spam** or **Not Spam**
4. Confidence score is displayed

## Project by
Bhrigushi Sharma — BCA Student, MAIMS Delhi  
[Portfolio](https://bhrigushi.github.io) | [GitHub](https://github.com/Bhrigushi)
