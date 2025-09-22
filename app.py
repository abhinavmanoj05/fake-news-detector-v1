from flask import Flask, request, render_template_string

import re
import joblib
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load('model.joblib')
vectorizer = joblib.load('vectorizer.joblib')

def clean_text(text):
  text = re.sub(r'http\S+', '', text)
  text = re.sub(r'[^a-zA-Z ]', '', text)
  text = text.lower()
  return text

# --- Web app routes ---

@app.route('/', methods=['GET', 'POST'])
def index():
  prediction = None
  reliability = None
  confidence_fake = None
  confidence_true = None
  if request.method == 'POST':
    user_text = request.form['text']
    cleaned = clean_text(user_text)
    features = vectorizer.transform([cleaned])
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    label = 'True News' if pred == 1 else 'Fake News'
    reliability = f'{max(proba)*100:.1f}'
    confidence_fake = f'{proba[0]*100:.1f}'
    confidence_true = f'{proba[1]*100:.1f}'
    prediction = label
  from flask import render_template
  return render_template('index.html', prediction=prediction, reliability=reliability, confidence_fake=confidence_fake, confidence_true=confidence_true)

if __name__ == '__main__':
    app.run(debug=True)
