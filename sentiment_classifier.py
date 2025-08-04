import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ---------- 1. Data ----------
data = {
    "text": [
        "This movie was amazing and thrilling",
        "Worst movie ever. Total waste of time",
        "The plot was okay, but nothing special",
        "Absolutely loved the acting and story",
        "Terrible direction and boring scenes",
        "Good effort but poorly executed",
        "A masterpiece with stunning visuals",
        "The acting was terrible and boring",
        "It was an average film with a weak ending",
        "Fantastic experience, would watch again",
        "Not worth the hype, very disappointing"
    ],
    "sentiment": [
        "positive","negative","neutral","positive","negative",
        "neutral","positive","negative","neutral","positive","negative"
    ]
}
df = pd.DataFrame(data)
print(df.head())          # quick sanity-check

# ---------- 2. Train / test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["sentiment"], test_size=0.2, random_state=42
)

# ---------- 3. Vectorize & train ----------
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ---------- 4. Evaluate ----------
y_pred = model.predict(X_test_vec)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------- 5. Live prediction loop ----------
while True:
    user_input = input("\nType a movie review (or 'exit' to quit):\n> ")
    if user_input.lower() == "exit":
        break
    user_vec = vectorizer.transform([user_input])
    print("Predicted Sentiment:", model.predict(user_vec)[0])
