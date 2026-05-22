from flask import Flask, request, render_template, url_for
import pickle
import re
import numpy as np

app = Flask(__name__)

# Load model and vectorizer
try:
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
except FileNotFoundError:
    print("Error: Model or Vectorizer not found. Please run train_model.py first.")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "")
    if not text:
        return render_template("index.html")

    cleaned_text = clean_text(text)
    transformed = vectorizer.transform([cleaned_text])
    
    # Predict class
    prediction_idx = model.predict(transformed)[0]
    prediction = "Positive" if prediction_idx == 1 else "Negative"
    
    # Get confidence (if model supports it)
    confidence = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(transformed)[0]
        confidence = probs[prediction_idx]

    return render_template(
        "index.html", 
        prediction=prediction, 
        confidence=confidence,
        original_text=text
    )

if __name__ == "__main__":
    app.run(debug=True, port=8080)