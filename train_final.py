import pandas as pd
import pickle

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Load training data
data = pd.read_csv("data/train.csv")

# Separate features and target
X = data.drop(["SalePrice", "Id"], axis=1)
y = data["SalePrice"]

# Identify numerical and categorical columns
num_features = X.select_dtypes(include="number").columns
cat_features = X.select_dtypes(include=["object", "str"]).columns

# Numerical pipeline
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical pipeline
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", cat_pipeline, cat_features)
])

# Final model
final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Train on all data
final_model.fit(X, y)

# Save final model
with open("house_price_model_final.pkl", "wb") as file:
    pickle.dump(final_model, file)

print("Final Model Trained Successfully!")
print("Training Rows:", len(X))
print("Model Saved Successfully!")
