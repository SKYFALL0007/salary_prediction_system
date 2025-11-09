from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load trained model
model_path = os.path.join(os.path.dirname(__file__), "../models/salary_model.pkl")
model = joblib.load(model_path)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        experience = float(request.form["experience"])
        prediction = model.predict(np.array([[experience]]))[0]
        return render_template("index.html", prediction_text=f"💰 Predicted Salary: ₹{prediction:,.2f}")
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")

if __name__ == "__main__":
    print("✅ Flask app running at http://127.0.0.1:5000/")
    app.run(debug=True)