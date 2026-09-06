"""Forecast daily component demand and create a LinkedIn-ready chart."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from xgboost import XGBRegressor


def build_demand_data() -> pd.DataFrame:
    """Generate daily demand data with trend, weekly seasonality, and promotions."""
    np.random.seed(42)
    dates = pd.date_range(start="2025-01-01", end="2026-08-31", freq="D")
    number_of_days = len(dates)

    base_demand = 150
    trend = np.linspace(0, 80, number_of_days)
    weekly_pattern = np.sin(np.arange(number_of_days) * (2 * np.pi / 7)) * 30
    noise = np.random.normal(0, 15, number_of_days)
    promo_spikes = np.where(
        np.random.rand(number_of_days) > 0.97,
        np.random.randint(60, 120, number_of_days),
        0,
    )
    daily_demand = base_demand + trend + weekly_pattern + noise + promo_spikes

    data = pd.DataFrame({"demand": daily_demand}, index=dates)
    data["demand"] = data["demand"].clip(lower=0).astype(int)
    return data


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create lag, rolling, and calendar features using only prior demand."""
    data = data.copy()
    data["lag_1"] = data["demand"].shift(1)
    data["lag_7"] = data["demand"].shift(7)
    data["lag_14"] = data["demand"].shift(14)
    data["rolling_mean_7"] = data["demand"].shift(1).rolling(7).mean()
    data["rolling_std_7"] = data["demand"].shift(1).rolling(7).std()
    data["day_of_week"] = data.index.dayofweek
    data["month"] = data.index.month
    return data.dropna()


def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_palette("muted")

    data = add_features(build_demand_data())
    split_date = data.index.max() - pd.Timedelta(days=45)
    train = data[data.index < split_date]
    test = data[data.index >= split_date]
    feature_columns = data.columns.drop("demand")

    model = XGBRegressor(
        n_estimators=150,
        learning_rate=0.04,
        max_depth=5,
        random_state=42,
        n_jobs=1,
    )
    model.fit(train[feature_columns], train["demand"])

    predictions = model.predict(test[feature_columns])
    test_copy = test.copy()
    test_copy["predicted_demand"] = predictions.astype(int)

    mae = mean_absolute_error(test["demand"], predictions)
    mape = mean_absolute_percentage_error(test["demand"], predictions) * 100

    lead_time_days = 3
    z_score = 1.65
    avg_daily_demand = test_copy["predicted_demand"].mean()
    demand_std = train["demand"].std()
    safety_stock = int(z_score * demand_std * np.sqrt(lead_time_days))
    test_copy["safety_stock"] = safety_stock
    test_copy["reorder_point"] = avg_daily_demand * lead_time_days + safety_stock

    plt.figure(figsize=(13, 6.5))
    plt.plot(
        train.index[-60:],
        train["demand"].iloc[-60:],
        label="Historical Demand",
        color="#4A5568",
        alpha=0.6,
        linewidth=1.5,
    )
    plt.plot(
        test_copy.index,
        test_copy["demand"],
        label="Actual Demand (Test)",
        color="#1A202C",
        linewidth=2,
    )
    plt.plot(
        test_copy.index,
        test_copy["predicted_demand"],
        label=f"AI Forecast (MAPE: {mape:.1f}%)",
        color="#3182CE",
        linestyle="--",
        linewidth=2,
    )
    plt.axhline(
        y=safety_stock,
        color="#E53E3E",
        linestyle=":",
        label="Safety Stock Threshold",
        linewidth=2,
    )
    plt.title(
        "Financial Inventory Demand Forecaster (XGBoost)",
        fontsize=16,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Timeline", fontsize=12)
    plt.ylabel("Units Demanded", fontsize=12)
    plt.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")
    plt.tight_layout()
    plt.savefig("inventory_forecast_linkedin.png", dpi=300)
    plt.close()

    print(f"Chart saved successfully! MAE: {mae:.2f} units, MAPE: {mape:.2f}%")
    print(f"Safety stock: {safety_stock} units")
    print(f"Reorder point: {test_copy['reorder_point'].iloc[0]:.2f} units")


if __name__ == "__main__":
    main()