import pickle
import re
import os

# Ensure paths match workspace
base_path = "a:/assignment2"

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# Load model and vectorizer
try:
    model = pickle.load(open(os.path.join(base_path, "model.pkl"), "rb"))
    vectorizer = pickle.load(open(os.path.join(base_path, "vectorizer.pkl"), "rb"))
except Exception as e:
    print(f"Error loading model/vectorizer: {e}")
    exit(1)

test_texts = ["bad day", "I love this", "good day", "horrible day", "bad test"]

for text in test_texts:
    cleaned = clean_text(text)
    transformed = vectorizer.transform([cleaned])
    prediction_idx = model.predict(transformed)[0]
    prediction = "Positive" if prediction_idx == 1 else "Negative"
    
    probs = model.predict_proba(transformed)[0]
    confidence = probs[prediction_idx]
    
    print(f"Text: '{text}' -> Result: {prediction} (Confidence: {confidence:.4f})")
    print(f"Index: {prediction_idx}, Probs: {probs}")
