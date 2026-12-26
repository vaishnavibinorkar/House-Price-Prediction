import pandas as pd
import pickle

# Load final trained model
with open("house_price_model_final.pkl", "rb") as file:
    model = pickle.load(file)

# Load Kaggle test data
test_data = pd.read_csv("data/test.csv")

# Remove Id column
X_test = test_data.drop("Id", axis=1)

# Generate predictions
predictions = model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    "Id": test_data["Id"],
    "SalePrice": predictions
})

# Save CSV
submission.to_csv("submission.csv", index=False)

print("Final Submission Created Successfully!")
print(submission.head())
print("Total Predictions:", len(submission))