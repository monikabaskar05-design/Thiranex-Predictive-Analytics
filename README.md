# Thiranex Internship – Predictive Analytics Using Historical Data

## Project Overview
This project focuses on analyzing historical sales data and forecasting future sales trends using Machine Learning.

The objective is to identify sales patterns, build a predictive model, evaluate its performance, and forecast future monthly sales.

## Dataset
- Dataset: Sample Superstore
- Total Records: 9,994
- Total Columns: 21
- Historical Period: 2014–2017
- Aggregated Records: 48 monthly sales records

## Data Preprocessing
- Loaded the Superstore dataset using Pandas.
- Converted Order Date into datetime format.
- Sorted records chronologically.
- Aggregated sales data monthly.
- Created time-based and seasonal features for prediction.

## Exploratory Data Analysis
Performed monthly sales analysis to understand historical trends.

Key findings:
- Total Monthly Records: 48
- Average Monthly Sales: $47,858.35
- Highest Monthly Sales: $118,447.83
- Lowest Monthly Sales: $4,519.89

## Predictive Model
**Algorithm:** Linear Regression

The model uses:
- Time Index
- Monthly Seasonal Features

The dataset was divided chronologically:
- Training Data: First 42 months
- Testing Data: Last 6 months

## Model Evaluation

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 14,344.80 |
| Root Mean Squared Error (RMSE) | 18,174.01 |
| R² Score | 0.35 |

The model explains approximately 35% of the variation in the test sales data.

## Future Sales Forecast

The trained model forecasts sales for the next six months:

| Month | Predicted Sales |
|---|---:|
| January 2018 | 37,789.60 |
| February 2018 | 28,996.20 |
| March 2018 | 65,309.76 |
| April 2018 | 48,498.92 |
| May 2018 | 52,815.59 |
| June 2018 | 52,238.06 |

## Visualizations

The project generates the following visualizations:

1. Monthly Sales Trend
2. Actual vs Predicted Sales
3. Future Monthly Sales Forecast

All visualization images are stored in the `visualizations` folder.

## Technologies Used
- Python 3.11.9
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## Project Structure

```text
Thiranex_Predictive_Analytics/
│
├── Dataset/
│   └── Sample - Superstore.csv
│
├── visualizations/
│   ├── monthly_sales_trend.png
│   ├── actual_vs_predicted.png
│   └── future_sales_forecast.png
│
├── predictive_analytics.py
├── sales_prediction.py
├── monthly_sales.csv
├── model_evaluation.csv
├── actual_vs_predicted.csv
├── future_sales_forecast.csv
└── README.md