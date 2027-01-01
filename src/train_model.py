from pathlib import Path

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Find the main project folder
BASE_DIR = Path(__file__).resolve().parents[1]

# Load prepared dataset
data = pd.read_csv(BASE_DIR / "data" / "prepared_data.csv")

# Sort records by date
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# Select input features 
X = data[["Product", "Price", "Day", "Month", "DayOfWeek"]]

# Select target column
y = data["Units_Sold"]

# Split data in date order (80% training, 20% testing)
split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Convert product names into numerical features
preprocessor = ColumnTransformer(
    transformers=[
        ("product", OneHotEncoder(handle_unknown="ignore"), ["Product"])
    ],
    remainder="passthrough"
)

# Create the forecasting model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5

print("DemandCast Model Training Completed!")
print("------------------------------------")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))

# Save trained model
output_folder = BASE_DIR / "outputs"
output_folder.mkdir(exist_ok=True)

joblib.dump(model, output_folder / "demand_model.pkl")

print("Model saved successfully!")