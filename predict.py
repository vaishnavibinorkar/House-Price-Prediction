import pandas as pd
import pickle

# Load Model
with open("house_price_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load Dataset for feature structure
data = pd.read_csv("data/train.csv")
X = data.drop(["SalePrice", "Id"], axis=1)

# Take sample house structure
new_house = X.iloc[[0]].copy()

# Get User Input
quality = int(input("Enter House Quality (1-10): "))
area = float(input("Enter Living Area: "))
garage = int(input("Enter Garage Capacity: "))

# Update Features
new_house.loc[:, "OverallQual"] = quality
new_house.loc[:, "GrLivArea"] = area
new_house.loc[:, "GarageCars"] = garage

# Predict Price
predicted_price = model.predict(new_house)

print("\nPredicted House Price: ₹", round(predicted_price[0], 2))