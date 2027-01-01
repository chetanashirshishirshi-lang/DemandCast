import pandas as pd

# Load the sales dataset
df = pd.read_csv("data/sales_data.csv")

# Display first five records
print("FIRST FIVE RECORDS")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Calculate total sales
print("\nTOTAL UNITS SOLD")
print(df["Units_Sold"].sum())

# Product-wise sales
print("\nPRODUCT-WISE SALES")
print(df.groupby("Product")["Units_Sold"].sum())