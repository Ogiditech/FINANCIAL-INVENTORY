# Financial Inventory — AI Demand Forecaster

**Forecasts daily product demand with machine learning and works out how much stock to keep.**

The script builds a demand history, trains an **XGBoost** model to predict the next 45 days, then calculates **safety stock** and a **reorder point** — and saves the result as a chart.

> Learning / portfolio project. It uses generated sample data (trend, weekly pattern, random promotions and noise), not real company data.

![Demand forecast chart](inventory_forecast_linkedin.png)

## What it does

1. **Creates sample demand data** — daily demand from Jan 2025 to Aug 2026
2. **Adds features** — previous-day, 7-day and 14-day demand, 7-day rolling average and spread, day of week and month
3. **Trains an XGBoost model** on the history and tests it on the last 45 days
4. **Measures accuracy** with MAE and MAPE
5. **Calculates stock levels** — safety stock (95% service level, 3-day lead time) and reorder point
6. **Saves a chart** of history, actual vs forecast demand, safety stock and reorder point to `inventory_forecast_linkedin.png`

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn

## Getting started

```bash
pip install -r requirements.txt
python inventory_forecaster.py
```

The chart is saved in the same folder.

## Author

Built by **Samuel Gideon Omurok** — [GitHub](https://github.com/Ogiditech) · [LinkedIn](https://www.linkedin.com/in/samuel-gideon-omurok-426749212)
