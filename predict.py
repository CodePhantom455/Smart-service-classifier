import joblib
import numpy as np

# Load trained model
model = joblib.load("models/service_classifier.pkl")

print("Model loaded! Type a service request to get its category (type 'quit' to exit).\n")

while True:
    text = input("Enter a service request: ")
    if text.lower() == "quit":
        break
    
    # Predict category
    prediction = model.predict([text])[0]
    
    # Predict probabilities
    probs = model.predict_proba([text])[0]
    class_probabilities = dict(zip(model.classes_, probs))
    
    print(f"Predicted Category: {prediction}")
    print("Confidence Scores:")
    for category, prob in class_probabilities.items():
        print(f"  {category}: {prob:.2f}")
    print()
