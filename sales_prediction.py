import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create output folder
os.makedirs("visualizations", exist_ok=True)

# Load monthly sales dataset
df = pd.read_csv("monthly_sales.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Feature Engineering
start_date = df["Date"].min()

def create_features(dates):
    dates = pd.to_datetime(dates)

    features = pd.DataFrame({
        "Time_Index": (
            (dates.dt.year - start_date.year) * 12
            + dates.dt.month - start_date.month
        )
    })

    month_categories = pd.Categorical(
        dates.dt.month,
        categories=range(1, 13)
    )

    month_dummies = pd.get_dummies(
        month_categories,
        prefix="Month",
        drop_first=True,
        dtype=int
    )

    return pd.concat(
        [features.reset_index(drop=True),
         month_dummies.reset_index(drop=True)],
        axis=1
    )


X = create_features(df["Date"])
y = df["Sales"]

# Chronological Train-Test Split
X_train = X.iloc[:-6]
X_test = X.iloc[-6:]

y_train = y.iloc[:-6]
y_test = y.iloc[-6:]

# Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict Test Data
y_pred = model.predict(X_test)

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("-" * 50)
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save Model Evaluation
evaluation = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2 Score"],
    "Value": [mae, rmse, r2]
})

evaluation.to_csv("model_evaluation.csv", index=False)

# Actual vs Predicted Results
results = pd.DataFrame({
    "Date": df["Date"].iloc[-6:].values,
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

results.to_csv("actual_vs_predicted.csv", index=False)

print("\nACTUAL VS PREDICTED SALES")
print("-" * 50)
print(results.round(2))

# Visualize Actual vs Predicted Sales
plt.figure(figsize=(12, 6))

plt.plot(
    results["Date"],
    results["Actual Sales"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    results["Date"],
    results["Predicted Sales"],
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Monthly Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig("visualizations/actual_vs_predicted.png")
plt.close()

# Forecast Next 6 Months
future_dates = pd.date_range(
    start=df["Date"].max() + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

future_features = create_features(pd.Series(future_dates))

future_predictions = model.predict(future_features)

forecast = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": future_predictions
})

forecast.to_csv("future_sales_forecast.csv", index=False)

print("\nNEXT 6 MONTHS SALES FORECAST")
print("-" * 50)
print(forecast.round(2))

# Visualize Future Forecast
plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)

plt.plot(
    forecast["Date"],
    forecast["Predicted Sales"],
    marker="o",
    linestyle="--",
    label="Forecasted Sales"
)

plt.title("Future Monthly Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig("visualizations/future_sales_forecast.png")
plt.close()

print("\nPredictive Analytics Completed Successfully!")
print("Evaluation, predictions and forecast files saved.")