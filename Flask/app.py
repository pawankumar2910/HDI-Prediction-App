# importing the necessary dependencies
import json
import os
import pickle

import numpy as np
from flask import Flask, render_template, request

# Flask - the framework used to run/serve our web application
app = Flask(__name__)  # initializing a flask app

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# loading the trained model
model = pickle.load(open(os.path.join(BASE_DIR, "HDI.pkl"), "rb"))

# loading the Country -> label-encoded id mapping produced during training
with open(os.path.join(BASE_DIR, "country_mapping.json")) as f:
    COUNTRY_MAPPING = json.load(f)

# sorted [(name, code), ...] for the dropdown, alphabetical by country name
COUNTRIES = sorted(COUNTRY_MAPPING.items(), key=lambda item: item[0])

FEATURE_NAMES = [
    "Country",
    "Life expectancy",
    "Mean years of schooling",
    "Gross national income (GNI) per capita",
    "Internet users",
]


def classify_hdi(score: float):
    """Map a predicted HDI score to its UN-style development tier."""
    if score < 0.55:
        return "Low HDI", "low"
    if score < 0.70:
        return "Medium HDI", "medium"
    if score < 0.80:
        return "High HDI", "high"
    if score <= 1.0:
        return "Very High HDI", "very-high"
    return "Out of range", "na"


@app.route("/")  # route to display the home page
def home():
    return render_template("home.html")  # rendering the home page


@app.route("/predict", methods=["GET"])  # route to display the prediction form
def predict_page():
    return render_template("indexnew.html", countries=COUNTRIES)


@app.route("/predict", methods=["POST"])  # route to show the prediction result
def predict():
    # reading the inputs given by the user
    country_code = float(request.form["country"])
    life_expectancy = float(request.form["life_expectancy"])
    mean_schooling = float(request.form["mean_schooling"])
    gni = float(request.form["gni"])
    internet_users = float(request.form["internet_users"])

    input_features = [country_code, life_expectancy, mean_schooling, gni, internet_users]
    features_value = np.array([input_features])

    import pandas as pd

    df = pd.DataFrame(features_value, columns=FEATURE_NAMES)

    # prediction using the loaded model
    output = model.predict(df)
    y_pred = round(float(np.ravel(output)[0]), 3)
    y_pred = max(0.0, min(1.0, y_pred))  # keep the score within the valid 0-1 range

    tier_label, tier_class = classify_hdi(y_pred)

    return render_template(
        "resultnew.html",
        score=f"{y_pred:.2f}",
        tier_label=tier_label,
        tier_class=tier_class,
    )


if __name__ == "__main__":
    # running the app
    app.run(debug=True, port=5000)
