import pandas as pd

# Load sales dataset
df = pd.read_csv("data/sales_data.csv")

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Create date features
df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek

# Convert product names into numbers
df["Product_Code"] = df["Product"].astype("category").cat.codes

# Save prepared dataset
df.to_csv("data/prepared_data.csv", index=False)

print("Data preparation completed!")
print(df.head())
print("Total records:", len(df))