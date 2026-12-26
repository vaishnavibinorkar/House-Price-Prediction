
from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained ML model
with open("house_price_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load training data
data = pd.read_csv("data/train.csv")
X_reference = data.drop(["SalePrice", "Id"], axis=1)

# Create a typical reference house
reference = {}

for col in X_reference.columns:
    if pd.api.types.is_numeric_dtype(X_reference[col]):
        reference[col] = X_reference[col].median()
    else:
        reference[col] = X_reference[col].mode(dropna=True)[0]

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    quality = int(request.form["quality"])
    area = float(request.form["area"])
    garage = int(request.form["garage"])

    # Create input for prediction
    new_house = pd.DataFrame([reference])

    new_house["OverallQual"] = quality
    new_house["GrLivArea"] = area
    new_house["GarageCars"] = garage

    # Predict house price
    predicted_price = model.predict(new_house)[0]

    return render_template(
        "result.html",
        price=round(predicted_price, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)
