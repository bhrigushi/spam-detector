"""
Train a Naive Bayes spam classifier and save it.
Run this once to generate model.pkl and vectorizer.pkl
"""
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Training data - spam and ham (not spam) messages
spam_messages = [
    "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!",
    "FREE entry in 2 a weekly competition to win FA Cup Final tickets!",
    "You have been selected for a cash prize of $5000. Call now to claim.",
    "URGENT: Your account has been compromised. Verify your details immediately.",
    "Get rich quick! Make $500 a day working from home. No experience needed.",
    "You are a winner! Click the link to claim your prize money.",
    "Lose weight fast with this one weird trick! Doctors hate him.",
    "Buy cheap meds online! No prescription needed. Best prices guaranteed.",
    "Your loan has been approved for $10,000. Click here to receive funds.",
    "HOT SINGLES in your area want to meet you tonight! Click here.",
    "LIMITED TIME OFFER: 90% off luxury watches. Today only!",
    "You've been pre-selected for our exclusive credit card with 0% APR!",
    "Claim your free iPhone 15 now! Only 3 left. Act fast!",
    "Investment opportunity! Double your money in 30 days guaranteed.",
    "FREE TEXT: Win a top Sony DVD player for your family! Call now!",
    "Urgent! Your PayPal account needs verification. Click to avoid suspension.",
    "Make money fast online! Earn $1000 per week guaranteed.",
    "You won 2nd prize in our lottery. Send your bank details to claim.",
    "Exclusive deal for you! Buy 1 get 3 free on all items. Limited offer.",
    "Your computer is infected with a virus! Call our toll-free number now.",
    "WINNER! You've been selected to receive a $900 prize reward.",
    "Call now and get a free consultation. No strings attached.",
    "Earn money from home! Just 2 hours a day, $500 weekly income.",
    "Special promotion! You have been chosen to receive our best offer.",
    "Act now! This offer expires in 24 hours. Don't miss out!",
]

ham_messages = [
    "Hey, are you free to catch up this weekend?",
    "Can you send me the notes from today's lecture?",
    "The project deadline is next Friday. Let's plan a meeting.",
    "I'll be a little late today, probably 10 minutes.",
    "Did you watch the game last night? It was amazing!",
    "Can we reschedule our meeting to 3pm instead?",
    "Happy birthday! Hope you have a wonderful day.",
    "The assignment is due tomorrow. Have you started?",
    "Let me know when you're free for a call this week.",
    "Thanks for your help yesterday, really appreciated it.",
    "I've attached the report you asked for. Please review.",
    "The class is cancelled tomorrow. Professor sent an email.",
    "Can you pick up some groceries on your way home?",
    "The weather looks good this weekend, want to go hiking?",
    "I finished reading that book you recommended. It was great!",
    "Reminder: Team meeting at 10am in the conference room.",
    "Could you review my code when you get a chance?",
    "Looking forward to seeing you at the event on Saturday.",
    "The library books are due back by end of this week.",
    "Great work on the presentation today, very impressive!",
    "I'm working from home today. Ping me on chat if needed.",
    "Can you share the agenda for tomorrow's meeting?",
    "The internet connection at home is not working today.",
    "Let's grab lunch together sometime this week.",
    "Just checking in — how are you doing with the project?",
    "Please find attached the invoice for last month.",
    "The new semester schedule has been posted online.",
    "Are you joining us for the study session tonight?",
    "I sent you an email with all the details. Please check.",
    "Thanks for getting back to me so quickly!",
]

texts = spam_messages + ham_messages
labels = ['spam'] * len(spam_messages) + ['ham'] * len(ham_messages)

# Build pipeline: TF-IDF + Naive Bayes
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)),
    ('clf', MultinomialNB(alpha=0.1)),
])

pipeline.fit(texts, labels)

# Save model
save_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(save_dir, 'model.pkl'), 'wb') as f:
    pickle.dump(pipeline, f)

print("Model trained and saved successfully!")
print(f"Training samples: {len(texts)} ({len(spam_messages)} spam, {len(ham_messages)} ham)")
