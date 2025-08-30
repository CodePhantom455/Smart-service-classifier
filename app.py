from flask import Flask, request, render_template_string
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("models/service_classifier_rf.pkl")
vectorizer = joblib.load("models/vectorizer_rf.pkl")

# Simple HTML template
html = """
<!doctype html>
<title>Smart Service Classifier</title>
<h2>Enter your service request:</h2>
<form method=post>
  <input type=text name=text size=60>
  <input type=submit value=Predict>
</form>
{% if prediction %}
<h3>Predicted Category: {{ prediction }}</h3>
<h4>Confidence Scores:</h4>
<ul>
{% for category, prob in confidences.items() %}
  <li>{{ category }}: {{ prob }}</li>
{% endfor %}
</ul>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidences = None
    if request.method == "POST":
        text = request.form["text"]
        X_vec = vectorizer.transform([text])
        prediction = model.predict(X_vec)[0]
        probs = model.predict_proba(X_vec)[0]
        confidences = {cls: f"{prob:.2f}" for cls, prob in zip(model.classes_, probs)}
    return render_template_string(html, prediction=prediction, confidences=confidences)

if __name__ == "__main__":
    app.run(debug=True)
