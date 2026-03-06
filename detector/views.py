import pickle
import os
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ml', 'model.pkl')

def load_model():
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

model = load_model()

def index(request):
    result = None
    confidence = None
    message = ''
    is_spam = None

    if request.method == 'POST':
        message = request.POST.get('message', '').strip()
        if message:
            prediction = model.predict([message])[0]
            proba = model.predict_proba([message])[0]
            is_spam = prediction == 'spam'
            confidence = round(max(proba) * 100, 1)
            result = 'SPAM' if is_spam else 'NOT SPAM'

    return render(request, 'detector/index.html', {
        'result': result,
        'confidence': confidence,
        'message': message,
        'is_spam': is_spam,
    })
