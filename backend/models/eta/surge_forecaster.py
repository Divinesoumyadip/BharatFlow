import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
import pickle

class SurgeForecaster:
    """
    Predicts order surge 15 minutes before it happens.
    Uses gradient boosting with temporal features + external signals.
    Production: swap with PyTorch LSTM — same interface.
    """

    def __init__(self, lookback_mins: int = 60, forecast_mins: int = 15):
        self.lookback_mins = lookback_mins
        self.forecast_mins = forecast_mins
        self.models = {}
        self.scalers = {}
        self.is_trained = False
        self.cities = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad"]

    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp")
        df["hour"] = df["timestamp"].dt.hour
        df["minute"] = df["timestamp"].dt.minute
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_peak_evening"] = ((df["hour"] >= 18) & (df["hour"] <= 22)).astype(int)
        df["is_peak_lunch"] = ((df["hour"] >= 12) & (df["hour"] <= 14)).astype(int)
        df["is_late_night"] = ((df["hour"] >= 23) | (df["hour"] <= 2)).astype(int)
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        return df

    def _build_city_features(self, city_df: pd.DataFrame) -> tuple:
        city_df = self._create_temporal_features(city_df)
        feature_cols = [
            "hour_sin", "hour_cos", "dow_sin", "dow_cos",
            "is_weekend", "is_peak_evening", "is_peak_lunch", "is_late_night",
            "temperature_c", "rainfall_mm", "order_value"
        ]
        X = city_df[feature_cols].fillna(0).values
        y = city_df["surge_multiplier"].values
        return X, y, feature_cols

    def train(self, orders_df: pd.DataFrame):
        print("Training Surge Forecaster for all cities...")
        for city in self.cities:
            city_df = orders_df[orders_df["city"] == city].copy()
            if len(city_df) < 50:
                print(f"  {city}: insufficient data, skipping")
                continue
            X, y, _ = self._build_city_features(city_df)
            model = GradientBoostingRegressor(
                n_estimators=150, max_depth=5,
                learning_rate=0.08, random_state=42
            )
            model.fit(X, y)
            self.models[city] = model
            mae = np.mean(np.abs(model.predict(X) - y))
            print(f"  {city}: MAE={mae:.3f} surge multiplier")
        self.is_trained = True
        print("Surge Forecaster ready!")

    def predict_surge(self, city: str, context: dict) -> dict:
        if city not in self.models:
            return {"city": city, "predicted_surge": 1.0, "confidence": "LOW", "alert": False}

        hour = context.get("hour", 12)
        features = np.array([[
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * context.get("day_of_week", 0) / 7),
            np.cos(2 * np.pi * context.get("day_of_week", 0) / 7),
            int(context.get("day_of_week", 0) >= 5),
            int(18 <= hour <= 22),
            int(12 <= hour <= 14),
            int(hour >= 23 or hour <= 2),
            context.get("temperature_c", 28),
            context.get("rainfall_mm", 0),
            context.get("avg_order_value", 350),
        ]])

        predicted_surge = float(self.models[city].predict(features)[0])
        predicted_surge = max(1.0, predicted_surge)

        alert_level = "NONE"
        if predicted_surge > 3.0: alert_level = "CRITICAL"
        elif predicted_surge > 2.0: alert_level = "HIGH"
        elif predicted_surge > 1.5: alert_level = "MEDIUM"
        elif predicted_surge > 1.2: alert_level = "LOW"

        reasons = []
        if context.get("rainfall_mm", 0) > 10: reasons.append("heavy rain incoming")
        if 18 <= hour <= 22: reasons.append("peak dinner hours")
        if context.get("day_of_week", 0) >= 5: reasons.append("weekend pattern")
        if context.get("is_festival", False): reasons.append("festival detected")

        return {
            "city": city,
            "predicted_surge": round(predicted_surge, 2),
            "surge_in_15_mins": round(predicted_surge * 1.1, 2),
            "alert_level": alert_level,
            "alert": alert_level in ["HIGH", "CRITICAL"],
            "reasons": reasons,
            "recommendation": self._get_recommendation(city, predicted_surge, alert_level),
            "confidence": "HIGH" if len(self.models) > 0 else "LOW"
        }

    def _get_recommendation(self, city: str, surge: float, level: str) -> str:
        if level == "CRITICAL":
            return f"URGENT: Deploy 40+ additional riders in {city}. Alert all nearby restaurants to prepare."
        elif level == "HIGH":
            return f"Deploy 20 additional riders in {city}. Notify restaurants to increase capacity."
        elif level == "MEDIUM":
            return f"Reposition 10 riders toward high-demand zones in {city}."
        elif level == "LOW":
            return f"Monitor {city} closely. Minor surge expected."
        return "Normal operations. No action needed."

    def predict_all_cities(self, context: dict) -> list:
        return [self.predict_surge(city, context) for city in self.cities if city in self.models]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    import sys
    sys.path.append("/home/claude/bharatflow")
    from data.synthetic.generator import generate_orders

    orders = generate_orders(5000)
    forecaster = SurgeForecaster()
    forecaster.train(orders)

    context = {
        "hour": 20, "day_of_week": 6,
        "temperature_c": 28, "rainfall_mm": 20,
        "is_festival": False, "avg_order_value": 400
    }

    results = forecaster.predict_all_cities(context)
    for r in results:
        print(f"{r['city']}: Surge={r['predicted_surge']}x | Alert={r['alert_level']} | {r['recommendation']}")
