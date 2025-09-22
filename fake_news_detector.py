import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load datasets
fake_df = pd.read_csv('Datasets/Fake.csv')
true_df = pd.read_csv('Datasets/True.csv')

# Add labels
fake_df['label'] = 0
true_df['label'] = 1

# Combine datasets
news_df = pd.concat([fake_df, true_df], ignore_index=True)

# Preprocessing function
def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'[^a-zA-Z ]', '', text)  # Remove non-letters
    text = text.lower()
    return text

news_df['text'] = news_df['text'].apply(clean_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    news_df['text'], news_df['label'], test_size=0.2, random_state=42, stratify=news_df['label'])

# Feature extraction
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Model training
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Evaluation
y_pred = model.predict(X_test_tfidf)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('Classification Report:')
print(classification_report(y_test, y_pred))

# Save model and vectorizer
import joblib
joblib.dump(model, 'model.joblib')
joblib.dump(vectorizer, 'vectorizer.joblib')

# Custom input prediction
def predict_custom_news(text):
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    label = 'True News' if pred == 1 else 'Fake News'
    print(f'Prediction: {label}')
    print(f'Confidence (Fake): {proba[0]:.2f}')
    print(f'Confidence (True): {proba[1]:.2f}')
    reliability = max(proba) * 100
    print(f'Reliability Score: {reliability:.1f}%')

if __name__ == "__main__":
    user_input = input("Enter news text to check if it's fake or true:\n")
    predict_custom_news(user_input)
