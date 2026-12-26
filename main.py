import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("data/train.csv")
plt.figure(figsize=(10, 5))

sns.histplot(data["SalePrice"], kde=True)

plt.title("House Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")

plt.show()
plt.figure(figsize=(10, 5))

sns.scatterplot(
    x=data["GrLivArea"],
    y=data["SalePrice"]
)

plt.title("House Area vs House Price")
plt.xlabel("Living Area")
plt.ylabel("Sale Price")

plt.show()
plt.figure(figsize=(10, 5))

sns.boxplot(
    x=data["OverallQual"],
    y=data["SalePrice"]
)

plt.title("House Quality vs House Price")
plt.xlabel("Overall Quality")
plt.ylabel("Sale Price")

plt.show()
# Select important features

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "YearBuilt",
    "LotArea",
    "BedroomAbvGr",
    "FullBath"
]

X = data[features]

y = data["SalePrice"]

print("Selected Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

from sklearn.linear_model import LinearRegression

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

print("Model Training Completed!")
# Predict House Prices
y_pred = model.predict(X_test)

print("Predicted House Prices:")
print(y_pred[:10])

print("\nActual House Prices:")
print(y_test[:10].values)
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Performance:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create Random Forest Model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train Model
rf_model.fit(X_train, y_train)

# Predict
rf_pred = rf_model.predict(X_test)

# Evaluate
print("Random Forest Performance:")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("MSE:", mean_squared_error(y_test, rf_pred))
print("R2 Score:", r2_score(y_test, rf_pred))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)

plt.figure(figsize=(10, 5))
sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)

plt.title("Feature Importance")
plt.show()

# Full Dataset Features

X_full = data.drop(["SalePrice", "Id"], axis=1)
y_full = data["SalePrice"]

print("Total Features:", X_full.shape)
print("Numerical Features:", X_full.select_dtypes(include="number").shape)
print("Categorical Features:", X_full.select_dtypes(include="object").shape)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Separate Numerical and Categorical Features
num_features = X_full.select_dtypes(include="number").columns
cat_features = X_full.select_dtypes(include=["object", "str"]).columns

# Numerical Preprocessing
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical Preprocessing
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine Both Pipelines
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", cat_pipeline, cat_features)
])

# Complete ML Pipeline
full_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

print("Preprocessing Pipeline Created!")
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Split Full Dataset
X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    X_full,
    y_full,
    test_size=0.2,
    random_state=42
)

# Train Full Model
full_model.fit(X_train_full, y_train_full)

print("Full Dataset Model Training Completed!")

# Predictions
full_pred = full_model.predict(X_test_full)

# Evaluation
print("\nFull Dataset Model Performance:")
print("MAE:", mean_absolute_error(y_test_full, full_pred))
print("MSE:", mean_squared_error(y_test_full, full_pred))
print("R2 Score:", r2_score(y_test_full, full_pred))
import pickle

# Save Model
with open("house_price_model.pkl", "wb") as file:
    pickle.dump(full_model, file)

print("Model Saved Successfully!")