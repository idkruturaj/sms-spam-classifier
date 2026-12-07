import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
# Small labeled dataset of SMS messages (1 = spam, 0 = normal)
messages = [
    ("Win a free iPhone now! Click here to claim", 1),
    ("Hey, are we still meeting for practicals at 2?", 0),
    ("URGENT! Your bank account is suspended. Verify today", 1),
    ("Can you send me the Python lab notes?", 0),
    ("Congratulations! You won Rs 50,000 cash prize", 1),
    ("Let's grab chai after the lecture", 0),
    ("Free entry in 2 a weekly competition! Text WIN", 1),
    ("Did you submit the assignment on the portal?", 0),
    ("Claim your free gift voucher before midnight", 1),
    ("I will call you once I reach the hostel", 0),
]
df = pd.DataFrame(messages, columns=["text", "label"])
# Convert text into word-count features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]
# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
# Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)
# Check accuracy and test a sample message
preds = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, preds) * 100, 1), "%")

sample = vectorizer.transform(["Free cash reward! Click link now"])
print("Prediction (1=Spam, 0=Normal):", model.predict(sample)[0])
