import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
import pickle
import re

# 1. More balanced and keyword-rich synthetic dataset
pos_texts = [
    "I love this product, it's absolutely amazing!",
    "Very good service and friendly staff.",
    "Excellent work, truly exceeded my expectations.",
    "The best purchase I have made this year!",
    "I'm so happy with this result, highly recommended.",
    "Great value for the price, very satisfied.",
    "I had a wonderful time using this app.",
    "Fast, reliable and very easy to use.",
    "Pure perfection, simply brilliant.",
    "Surprisingly good, I will buy again.",
    "What a great day it is!",
    "I am feeling so positive today.",
    "This is fantastic and awesome.",
    "I highly appreciate your help.",
    "The food was delicious and the mood was perfect.",
    "I am so glad everything worked out.",
    "Super happy with the new update.",
    "Everything is going great for me.",
    "I love my life and my work.",
    "Good morning, have a nice day!",
    "I am really impressed by this.",
    "Simply the best experience ever.",
    "Truly wonderful and heart-warming.",
    "I am so excited for this!",
    "This is a masterpiece.",
    "Excellent day ahead!",
    "It was an excellent day.",
    "Feeling excellent today.",
    "This service is excellent.",
    "Excellent quality and fast service.",
    "I am happy today.",
    "Everything is good.",
    "Have a nice day!"
]

neg_texts = [
    "Worst experience ever, I'm so disappointed.",
    "Not satisfied with the quality, would not recommend.",
    "Terrible quality and very slow delivery.",
    "Horrible customer support, stay away.",
    "Complete waste of money and time.",
    "Broken on arrival, zero stars if I could.",
    "So many bugs, it's practically unusable.",
    "I hate it, definitely not worth the price.",
    "Don't buy this, it's a scam.",
    "Awful experience, never again.",
    "What a bad day, everything is going wrong.",
    "I am feeling so negative and sad.",
    "This is terrible and disgusting.",
    "I really dislike this service.",
    "The food was cold and the mood was gloomy.",
    "I am so disappointed in this result.",
    "Terrible update, it broke everything.",
    "Nothing is working correctly today.",
    "I hate my life right now.",
    "Bad news, it failed again.",
    "I am really frustrated by this.",
    "Simply the worst experience ever.",
    "Truly awful and heart-breaking.",
    "I am so dreading this!",
    "This is a complete disaster.",
    "Bad day today.",
    "It was a bad day.",
    "So bad.",
    "Very bad quality.",
    "Feeling horrible.",
    "Terrible day.",
    "Horrible quality.",
    "I am sad."
]

data = {
    "text": pos_texts + neg_texts,
    "label": [1]*len(pos_texts) + [0]*len(neg_texts)
}

df = pd.DataFrame(data)

# 2. Basic Text Preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['text'] = df['text'].apply(clean_text)

# 3. Vectorization (TF-IDF)
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# 4. Train Boosting Model (Gradient Boosting)
# Using more estimators and a smaller learning rate to try to generalize better
model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42)
model.fit(X, y)

# 5. Save model and vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print(f"Model trained with {len(df)} samples and saved successfully!")