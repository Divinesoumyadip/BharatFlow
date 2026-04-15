import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from mapie.regression import MapieRegressor
import shap
import pickle

class ConformalETAPredictor:
    """
    Honest ETA prediction with uncertainty quantification using Conformal Prediction.
    Says '27-34 mins, 93% confident' instead of just '30 mins'.
    Uses MAPIE (Model-Agnostic Prediction Interval Estimator) wrapping XGBoost.
    """

    def __init__(self, confidence_level: float = 0.90):
        self.confidence_level = confidence_level
        self.base_model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            random_state=42
        )
        self.mapie = MapieRegressor(
            estimator=self.base_model,
            method="plus",
            cv=5,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.explainer = None
        self.feature_cols = [
            "hour", "day_of_week", "surge_multiplier",
            "temperature_c", "rainfall_mm", "order_value",
            "base_eta_mins", "is_festival", "is_cricket",
            "is_rain", "is_weekend"
        ]
        self.is_trained = False

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_festival"] = (df["event_type"] == "festival").astype(int)
        df["is_cricket"] = (df["event_type"] == "cricket_match").astype(int)
        df["is_rain"] = (df["event_type"] == "rain").astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0
        return df[self.feature_cols].fillna(0)

    def train(self, orders_df: pd.DataFrame):
        print("Training Conformal ETA Predictor...")
        X = self._prepare_features(orders_df)
        y = orders_df["actual_eta_mins"].values

        X_train, X_cal, y_train, y_cal = train_test_split(X, y, test_size=0.2, random_state=42)
        X_scaled = self.scaler.fit_transform(X_train)
        X_cal_scaled = self.scaler.transform(X_cal)

        X_full = np.vstack([X_scaled, X_cal_scaled])
        y_full = np.concatenate([y_train, y_cal])

        self.mapie.fit(X_full, y_full)
        self.explainer = shap.TreeExplainer(self.base_model)
        self.is_trained = True

        y_pred, y_pis = self.mapie.predict(X_full, alpha=1 - self.confidence_level)
        coverage = np.mean((y_full >= y_pis[:, 0, 0]) & (y_full <= y_pis[:, 1, 0]))
        mae = np.mean(np.abs(y_pred - y_full))
        print(f"MAE: {mae:.2f} mins | Coverage: {coverage:.3f} (target: {self.confidence_level})")

    def predict(self, order_data: dict) -> dict:
        if not self.is_trained:
            raise RuntimeError("Model not trained!")

        df = pd.DataFrame([order_data])
        X = self._prepare_features(df)
        X_scaled = self.scaler.transform(X)

        y_pred, y_pis = self.mapie.predict(X_scaled, alpha=1 - self.confidence_level)

        point_estimate = float(y_pred[0])
        lower = max(0, float(y_pis[0, 0, 0]))
        upper = float(y_pis[0, 1, 0])

        shap_values = self.explainer.shap_values(X_scaled)
        top_factors = self._get_top_factors(shap_values[0], X.iloc[0])

        return {
            "eta_minutes": round(point_estimate, 1),
            "eta_lower": round(lower, 1),
            "eta_upper": round(upper, 1),
            "confidence": self.confidence_level,
            "display": f"{int(lower)}-{int(upper)} mins, {int(self.confidence_level*100)}% confident",
            "top_delay_factors": top_factors,
            "uncertainty_type": self._classify_uncertainty(upper - lower)
        }

    def _get_top_factors(self, shap_vals: np.ndarray, features: pd.Series) -> list:
        factor_map = {
            "surge_multiplier": "high demand surge",
            "rainfall_mm": "heavy rainfall",
            "is_festival": "festival traffic",
            "is_cricket": "cricket match crowd",
            "hour": "peak hour congestion",
            "is_weekend": "weekend traffic",
            "temperature_c": "weather conditions",
            "base_eta_mins": "base distance"
        }
        top_idx = np.argsort(np.abs(shap_vals))[::-1][:3]
        return [factor_map.get(self.feature_cols[i], self.feature_cols[i])
                for i in top_idx if abs(shap_vals[i]) > 0.1]

    def _classify_uncertainty(self, interval_width: float) -> str:
        if interval_width < 5: return "LOW"
        elif interval_width < 12: return "MEDIUM"
        else: return "HIGH"

    def batch_predict(self, orders_df: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare_features(orders_df)
        X_scaled = self.scaler.transform(X)
        y_pred, y_pis = self.mapie.predict(X_scaled, alpha=1 - self.confidence_level)
        orders_df = orders_df.copy()
        orders_df["eta_predicted"] = y_pred
        orders_df["eta_lower"] = np.maximum(0, y_pis[:, 0, 0])
        orders_df["eta_upper"] = y_pis[:, 1, 0]
        orders_df["uncertainty"] = y_pis[:, 1, 0] - np.maximum(0, y_pis[:, 0, 0])
        return orders_df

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
    model = ConformalETAPredictor(confidence_level=0.90)
    model.train(orders)

    test_order = {
        "hour": 20, "day_of_week": 6, "surge_multiplier": 2.5,
        "temperature_c": 28, "rainfall_mm": 15, "order_value": 450,
        "base_eta_mins": 30, "event_type": "rain"
    }
    result = model.predict(test_order)
    print(f"\nETA Prediction: {result['display']}")
    print(f"Delay factors: {result['top_delay_factors']}")
    print(f"Uncertainty: {result['uncertainty_type']}")
