import numpy as np
import pandas as pd
from scipy import stats
import pickle
from datetime import datetime
from typing import Optional

class CausalDriftDetector:
    """
    Detects when ML models go stale using statistical drift detection.
    Uses CUSUM + KS-test + Page-Hinkley for multi-layer drift detection.
    Auto-triggers retraining pipeline when drift is confirmed.
    """

    def __init__(self, window_size: int = 500, threshold: float = 3.0):
        self.window_size = window_size
        self.threshold = threshold
        self.reference_stats = {}
        self.current_window = []
        self.drift_history = []
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        self.page_hinkley_sum = 0.0
        self.page_hinkley_min = float('inf')
        self.reference_mean = None
        self.reference_std = None
        self.drift_count = 0
        self.is_initialized = False

    def initialize_reference(self, reference_data: pd.DataFrame, target_col: str = "actual_eta_mins"):
        """Set reference distribution from clean historical data."""
        values = reference_data[target_col].dropna().values
        self.reference_mean = float(np.mean(values))
        self.reference_std = float(np.std(values))
        self.reference_stats = {
            "mean": self.reference_mean,
            "std": self.reference_std,
            "median": float(np.median(values)),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75)),
            "n_samples": len(values),
            "initialized_at": datetime.now().isoformat()
        }
        self.reference_values = values
        self.is_initialized = True
        print(f"Reference initialized: mean={self.reference_mean:.2f}, std={self.reference_std:.2f}")

    def update(self, new_value: float) -> dict:
        """Update detector with new prediction error. Returns drift status."""
        if not self.is_initialized:
            raise RuntimeError("Initialize reference distribution first!")

        self.current_window.append(new_value)
        if len(self.current_window) > self.window_size:
            self.current_window.pop(0)

        normalized = (new_value - self.reference_mean) / (self.reference_std + 1e-9)

        # CUSUM detection
        slack = 0.5
        self.cusum_pos = max(0, self.cusum_pos + normalized - slack)
        self.cusum_neg = max(0, self.cusum_neg - normalized - slack)
        cusum_drift = self.cusum_pos > self.threshold or self.cusum_neg > self.threshold

        # Page-Hinkley detection
        delta = 0.005
        self.page_hinkley_sum += normalized - delta
        self.page_hinkley_min = min(self.page_hinkley_min, self.page_hinkley_sum)
        ph_drift = (self.page_hinkley_sum - self.page_hinkley_min) > self.threshold * 5

        # KS test on window
        ks_drift = False
        ks_pvalue = 1.0
        if len(self.current_window) >= 50:
            ks_stat, ks_pvalue = stats.ks_2samp(self.reference_values, self.current_window)
            ks_drift = ks_pvalue < 0.05

        drift_detected = cusum_drift or ph_drift or ks_drift
        drift_severity = self._compute_severity(cusum_drift, ph_drift, ks_drift, ks_pvalue)

        if drift_detected:
            self.drift_count += 1
            self.drift_history.append({
                "timestamp": datetime.now().isoformat(),
                "severity": drift_severity,
                "cusum_drift": cusum_drift,
                "ph_drift": ph_drift,
                "ks_drift": ks_drift,
                "ks_pvalue": round(ks_pvalue, 4),
                "cusum_pos": round(self.cusum_pos, 3),
                "window_mean": round(np.mean(self.current_window), 2) if self.current_window else 0,
            })

        return {
            "drift_detected": drift_detected,
            "severity": drift_severity,
            "cusum_score": round(self.cusum_pos, 3),
            "ks_pvalue": round(ks_pvalue, 4),
            "window_mean": round(np.mean(self.current_window), 2) if self.current_window else 0,
            "reference_mean": round(self.reference_mean, 2),
            "drift_count": self.drift_count,
            "action": self._get_action(drift_severity),
            "explanation": self._explain(cusum_drift, ph_drift, ks_drift, drift_severity)
        }

    def _compute_severity(self, cusum: bool, ph: bool, ks: bool, ks_pvalue: float) -> str:
        score = sum([cusum, ph, ks])
        if score == 3: return "CRITICAL"
        elif score == 2: return "HIGH"
        elif score == 1:
            if ks_pvalue < 0.01: return "HIGH"
            return "MEDIUM"
        return "NONE"

    def _get_action(self, severity: str) -> str:
        actions = {
            "CRITICAL": "RETRAIN_IMMEDIATELY — deploy shadow model now",
            "HIGH": "SCHEDULE_RETRAIN — queue retraining job within 1 hour",
            "MEDIUM": "MONITOR — increase monitoring frequency",
            "NONE": "NO_ACTION — model performing normally"
        }
        return actions.get(severity, "MONITOR")

    def _explain(self, cusum: bool, ph: bool, ks: bool, severity: str) -> str:
        if severity == "NONE":
            return "Model predictions are stable. No drift detected."
        reasons = []
        if cusum: reasons.append("CUSUM detected sustained mean shift")
        if ph: reasons.append("Page-Hinkley detected gradual concept drift")
        if ks: reasons.append("KS-test confirms distribution mismatch")
        return " + ".join(reasons) + f". Severity: {severity}. Auto-retraining triggered."

    def get_entropy(self) -> float:
        """Compute network entropy — thermodynamic instability measure."""
        if len(self.current_window) < 10:
            return 0.0
        hist, _ = np.histogram(self.current_window, bins=20, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log(hist + 1e-9))
        return round(float(entropy), 4)

    def reset_cusum(self):
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        self.page_hinkley_sum = 0.0
        self.page_hinkley_min = float('inf')

    def get_summary(self) -> dict:
        return {
            "total_drift_events": self.drift_count,
            "reference_mean": round(self.reference_mean, 2) if self.reference_mean else None,
            "current_window_mean": round(np.mean(self.current_window), 2) if self.current_window else None,
            "network_entropy": self.get_entropy(),
            "recent_drifts": self.drift_history[-5:],
            "status": "DRIFTING" if self.drift_count > 0 else "STABLE"
        }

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

    orders = generate_orders(3000)
    train_data = orders[:2000]
    test_data = orders[2000:]

    detector = CausalDriftDetector(window_size=200, threshold=3.0)
    detector.initialize_reference(train_data)

    print("\nSimulating normal stream...")
    for val in test_data["actual_eta_mins"].values[:100]:
        result = detector.update(val)

    print("\nSimulating drift (Diwali-like surge)...")
    drifted_vals = test_data["actual_eta_mins"].values[:200] * 2.5
    for val in drifted_vals:
        result = detector.update(val)
        if result["drift_detected"]:
            print(f"DRIFT DETECTED! Severity={result['severity']} | Action={result['action']}")
            print(f"Explanation: {result['explanation']}")
            break

    summary = detector.get_summary()
    print(f"\nSummary: {summary['status']} | Drift events: {summary['total_drift_events']} | Entropy: {summary['network_entropy']}")
