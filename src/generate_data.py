import pandas as pd
import numpy as np

# Create sample sales data
np.random.seed(42)

dates = pd.date_range(
    start="2025-01-01",
    periods=90,
    freq="D"
)

products = ["Laptop", "Mobile", "Headphones"]

data = []

for product in products:
    for date in dates:
        units_sold = np.random.randint(5, 50)
        price = np.random.randint(500, 50000)

        data.append({
            "Date": date,
            "Product": product,
            "Units_Sold": units_sold,
            "Price": price
        })

# Convert data into a DataFrame
df = pd.DataFrame(data)

# Save dataset as CSV
df.to_csv("data/sales_data.csv", index=False)

print("DemandCast dataset created successfully!")
print(df.head())
print("Total records:", len(df))