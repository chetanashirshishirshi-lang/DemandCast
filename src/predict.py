from pathlib import Path
from datetime import datetime

import pandas as pd
import joblib

# Locate the project folder
BASE_DIR = Path(__file__).resolve().parents[1]

# Load the trained model
model_path = BASE_DIR / "outputs" / "demand_model.pkl"
model = joblib.load(model_path)

print("===== DemandCast Prediction System =====")

# Get information from the user
product = input("Enter product (Laptop/Headphones/Mobile): ")
price = float(input("Enter product price: "))
date_text = input("Enter date (YYYY-MM-DD): ")

# Convert date into features
date = datetime.strptime(date_text, "%Y-%m-%d")

input_data = pd.DataFrame([{
    "Product": product,
    "Price": price,
    "Day": date.day,
    "Month": date.month,
    "DayOfWeek": date.weekday()
}])

# Predict demand
prediction = model.predict(input_data)[0]

print("\n===== Prediction Result =====")
print("Product:", product)
print("Prediction Date:",date.strftime("%y-%m-%d"))
print("Predicted demand:", round(prediction, 2), "units")
print("================================")