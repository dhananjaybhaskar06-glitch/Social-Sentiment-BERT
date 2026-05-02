import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from preprocess import clean_text, preprocess_text

# Load dataset
df = pd.read_csv("data/social_media_data.csv")

# Text cleaning
df['clean'] = df['text'].apply(clean_text)
df['processed'] = df['clean'].apply(preprocess_text)

# Feature extraction
vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(df['processed'])
y = df['sentiment']

# Train on full dataset (for demo stability)
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# Predict on same data (demo purpose)
y_pred = model.predict(X)

# Evaluation
print(classification_report(y, y_pred, zero_division=1))

# Save model
import os

os.makedirs("models", exist_ok=True)

pickle.dump(model, open("models/sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

print("\n✅ Model trained and saved successfully!")