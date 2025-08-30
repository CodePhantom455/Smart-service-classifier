# diagnose.py
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# paths (adjust if needed)
DATA_PATH = "data/inquiries.csv"
MODEL_PATH = "models/service_classifier.pkl"
VECT_PATH = "models/vectorizer.pkl"

print("Loading data...")
df = pd.read_csv(DATA_PATH)
print("Rows:", len(df))
print(df['label'].value_counts(), "\n")

# Basic keyword coverage check for Web/AI
keywords = {
    "web": ["web", "website", "site", "e-commerce", "landing", "seo", "server"],
    "ai": ["chatbot", "ai", "machine learning", "deep learning", "nlp", "image recognition", "model"],
    "graphic": ["logo", "design", "poster", "banner", "brand", "thumbnail", "illustration"]
}

for k, kw_list in keywords.items():
    pattern = "|".join(kw_list)
    cnt = df[df['text'].str.contains(pattern, case=False, na=False)]
    print(f"Rows containing {k} keywords ({pattern}):", len(cnt))

print("\nChecking for duplicates in dataset:")
dups = df.duplicated().sum()
print("Duplicate rows:", dups)

# Train/test split to check leakage
X = df['text'].astype(str)
y = df['label'].astype(str)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
overlap = set(X_train).intersection(set(X_test))
print("Exact text overlap between train & test:", len(overlap))

# Load model & vectorizer
print("\nLoading model and vectorizer...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECT_PATH)

# check if vocabulary has important tokens
vocab = set(vectorizer.get_feature_names_out())
for token in ["website", "chatbot", "logo", "design"]:
    print(f"'{token}' in vectorizer vocab?:", token in vocab)

# Show predictions + probs for sample inputs
samples = [
    "I want a chat bot for my website",
    "Please design a logo for my new company",
    "Build me an e-commerce website with payment gateway",
    "Create an image recognition system to detect defects",
    "Write a Word document about our product"
]

print("\nSample predictions and probabilities:")
for s in samples:
    Xs = vectorizer.transform([s])
    pred = model.predict(Xs)[0]
    proba = model.predict_proba(Xs)[0] if hasattr(model, "predict_proba") else None
    print(f"\nInput: {s}")
    print("Predicted:", pred)
    if proba is not None:
        print("Class probs:", list(zip(model.classes_, np.round(proba, 3))))
    else:
        print("Model has no predict_proba()")

# Confusion matrix on test
print("\nEvaluating on held-out test set:")
X_test_vec = vectorizer.transform(X_test)
y_pred = model.predict(X_test_vec)
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
print("Confusion matrix (rows=actual, cols=pred):")
print(cm)
