import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("visualizations", exist_ok=True)

# Load Dataset
df = pd.read_csv("Dataset/Sample - Superstore.csv", encoding="latin1")

# Data Preprocessing
df["Order Date"] = pd.to_datetime(df["Order Date"])
df = df.sort_values("Order Date")

# Monthly Sales Aggregation
monthly_sales = df.resample(
    "MS", on="Order Date"
)["Sales"].sum().reset_index()

monthly_sales.columns = ["Date", "Sales"]

# Display Monthly Sales
print("\nMONTHLY SALES ANALYSIS")
print("-" * 50)
print(monthly_sales)

print("\nTotal Monthly Records:", len(monthly_sales))
print("\nAverage Monthly Sales:", monthly_sales["Sales"].mean())
print("\nHighest Monthly Sales:", monthly_sales["Sales"].max())
print("\nLowest Monthly Sales:", monthly_sales["Sales"].min())

# Save Monthly Sales Dataset
monthly_sales.to_csv("monthly_sales.csv", index=False)

# Monthly Sales Trend
plt.figure(figsize=(14, 6))
sns.lineplot(data=monthly_sales, x="Date", y="Sales", marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/monthly_sales_trend.png")
plt.close()

print("\nMonthly sales analysis completed!")
print("Monthly sales dataset and visualization saved successfully.")