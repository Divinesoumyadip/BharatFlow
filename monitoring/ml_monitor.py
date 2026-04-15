"""
BharatFlow — ML Monitoring Stack
Evidently: ML model drift reports
Prometheus: metrics collection
Grafana: dashboards (config files)
"""
import numpy as np
import pandas as pd
import json
import time
from datetime import datetime

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, ModelPerformancePreset
    from evidently.metrics import ColumnDriftMetric, DatasetDriftMetric
    HAS_EVIDENTLY = True
except ImportError:
    HAS_EVIDENTLY = False

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server, CollectorRegistry
    HAS_PROMETHEUS = True
except ImportError:
    HAS_PROMETHEUS = False


class BharatFlowMLMonitor:
    """
    Unified ML monitoring for all BharatFlow models.
    Evidently: drift detection reports
    Prometheus: real-time metrics
    """

    def __init__(self, port: int = 8001):
        self.port = port
        self.has_evidently = HAS_EVIDENTLY
        self.has_prometheus = HAS_PROMETHEUS
        self.registry = CollectorRegistry() if self.has_prometheus else None
        self._setup_prometheus_metrics()

    def _setup_prometheus_metrics(self):
        """Initialize Prometheus metrics for all models."""
        if not self.has_prometheus:
            self.metrics = {}
            return

        self.metrics = {
            "eta_predictions_total": Counter(
                "bharatflow_eta_predictions_total",
                "Total ETA predictions made",
                registry=self.registry
            ),
            "eta_mae": Gauge(
                "bharatflow_eta_mae_minutes",
                "Current ETA model MAE in minutes",
                registry=self.registry
            ),
            "eta_coverage": Gauge(
                "bharatflow_eta_conformal_coverage",
                "Conformal prediction coverage (target: 0.90)",
                registry=self.registry
            ),
            "fraud_detections_total": Counter(
                "bharatflow_fraud_detections_total",
                "Total fraud events detected",
                ["severity"],
                registry=self.registry
            ),
            "fraud_false_positive_rate": Gauge(
                "bharatflow_fraud_fpr",
                "Fraud model false positive rate",
                registry=self.registry
            ),
            "surge_prediction_error": Gauge(
                "bharatflow_surge_prediction_mae",
                "Surge forecaster MAE",
                ["city"],
                registry=self.registry
            ),
            "model_drift_score": Gauge(
                "bharatflow_model_drift_score",
                "Model drift detection score (>3.0 triggers retrain)",
                ["model_name"],
                registry=self.registry
            ),
            "network_entropy": Gauge(
                "bharatflow_network_entropy",
                "Thermodynamic entropy of logistics network",
                ["city"],
                registry=self.registry
            ),
            "inference_latency": Histogram(
                "bharatflow_inference_latency_seconds",
                "Model inference latency",
                ["model_name"],
                buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
                registry=self.registry
            ),
            "federated_round": Counter(
                "bharatflow_federated_rounds_total",
                "Total federated learning rounds completed",
                registry=self.registry
            ),
            "active_orders": Gauge(
                "bharatflow_active_orders",
                "Current active orders in system",
                ["city"],
                registry=self.registry
            ),
        }

    def record_eta_prediction(self, predicted: float, actual: float = None, latency: float = None):
        """Record ETA prediction metrics."""
        if self.has_prometheus:
            self.metrics["eta_predictions_total"].inc()
            if actual is not None:
                mae = abs(predicted - actual)
                self.metrics["eta_mae"].set(mae)
            if latency:
                self.metrics["inference_latency"].labels(model_name="eta").observe(latency)

    def record_fraud_detection(self, severity: str = "HIGH", latency: float = None):
        """Record fraud detection event."""
        if self.has_prometheus:
            self.metrics["fraud_detections_total"].labels(severity=severity).inc()
            if latency:
                self.metrics["inference_latency"].labels(model_name="fraud").observe(latency)

    def record_drift_score(self, model_name: str, score: float):
        """Record model drift score."""
        if self.has_prometheus:
            self.metrics["model_drift_score"].labels(model_name=model_name).set(score)

    def record_network_entropy(self, city: str, entropy: float):
        """Record network entropy per city."""
        if self.has_prometheus:
            self.metrics["network_entropy"].labels(city=city).set(entropy)

    def generate_evidently_drift_report(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict:
        """Generate Evidently data drift report."""
        if not self.has_evidently:
            return self._synthetic_drift_report(reference_data, current_data)

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_data, current_data=current_data)
        result = report.as_dict()

        drift_detected = result.get("metrics", [{}])[0].get("result", {}).get("dataset_drift", False)
        n_drifted = result.get("metrics", [{}])[0].get("result", {}).get("number_of_drifted_columns", 0)

        return {
            "drift_detected": drift_detected,
            "n_drifted_columns": n_drifted,
            "timestamp": datetime.now().isoformat(),
            "action": "RETRAIN" if drift_detected else "MONITOR",
            "evidently_report": result
        }

    def _synthetic_drift_report(self, ref_data: pd.DataFrame, curr_data: pd.DataFrame) -> dict:
        """Synthetic drift report when Evidently not available."""
        drift_scores = {}
        drifted = []
        for col in ref_data.select_dtypes(include=[np.number]).columns:
            if col in curr_data.columns:
                ref_mean, curr_mean = ref_data[col].mean(), curr_data[col].mean()
                ref_std = ref_data[col].std() + 1e-9
                z_score = abs(curr_mean - ref_mean) / ref_std
                drift_scores[col] = round(float(z_score), 4)
                if z_score > 2.0:
                    drifted.append(col)

        return {
            "drift_detected": len(drifted) > 0,
            "n_drifted_columns": len(drifted),
            "drifted_columns": drifted,
            "drift_scores": drift_scores,
            "timestamp": datetime.now().isoformat(),
            "action": "RETRAIN" if drifted else "MONITOR"
        }

    def start_metrics_server(self):
        """Start Prometheus metrics HTTP server."""
        if self.has_prometheus:
            start_http_server(self.port, registry=self.registry)
            print(f"Prometheus metrics server started on :{self.port}/metrics")
        else:
            print("Prometheus not available — metrics server not started")

    def simulate_metrics_stream(self, duration_secs: int = 10):
        """Simulate live metric updates for demo."""
        print(f"Simulating metrics stream for {duration_secs} seconds...")
        cities = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad"]
        start = time.time()
        n_updates = 0

        while time.time() - start < duration_secs:
            self.record_eta_prediction(
                predicted=30 + np.random.randn() * 5,
                actual=30 + np.random.randn() * 5,
                latency=np.random.uniform(0.001, 0.05)
            )
            if np.random.random() < 0.03:
                self.record_fraud_detection(
                    severity=np.random.choice(["LOW", "MEDIUM", "HIGH"]),
                    latency=np.random.uniform(0.05, 0.1)
                )
            for model in ["eta", "fraud", "surge", "drift", "federated"]:
                self.record_drift_score(model, np.random.uniform(0, 2.5))
            for city in cities:
                self.record_network_entropy(city, np.random.uniform(1.5, 3.5))
            n_updates += 1
            time.sleep(0.5)

        print(f"Simulated {n_updates} metric updates")


class GrafanaDashboardGenerator:
    """Generate Grafana dashboard JSON for BharatFlow."""

    def generate_dashboard(self) -> dict:
        return {
            "dashboard": {
                "title": "BharatFlow ML Monitoring",
                "tags": ["bharatflow", "ml", "logistics"],
                "panels": [
                    self._create_panel("ETA Model MAE", "bharatflow_eta_mae_minutes", 1),
                    self._create_panel("Network Entropy", "bharatflow_network_entropy", 2),
                    self._create_panel("Fraud Detections", "rate(bharatflow_fraud_detections_total[5m])", 3),
                    self._create_panel("Model Drift Score", "bharatflow_model_drift_score", 4),
                    self._create_panel("Inference Latency P99", "histogram_quantile(0.99, bharatflow_inference_latency_seconds_bucket)", 5),
                    self._create_panel("Active Orders", "bharatflow_active_orders", 6),
                ],
                "refresh": "5s",
                "time": {"from": "now-1h", "to": "now"}
            }
        }

    def _create_panel(self, title: str, metric: str, panel_id: int) -> dict:
        return {
            "id": panel_id,
            "title": title,
            "type": "timeseries",
            "targets": [{"expr": metric, "legendFormat": "{{city}} {{model_name}}"}],
            "gridPos": {"h": 8, "w": 12, "x": (panel_id % 2) * 12, "y": (panel_id // 2) * 8}
        }

    def save_dashboard(self, path: str = "./grafana_dashboard.json"):
        dashboard = self.generate_dashboard()
        with open(path, "w") as f:
            json.dump(dashboard, f, indent=2)
        print(f"Grafana dashboard saved to {path}")
        return dashboard


class PrometheusConfig:
    """Generate Prometheus scrape configuration."""

    def generate_config(self, api_host: str = "bharatflow-api", metrics_host: str = "bharatflow-monitor") -> dict:
        return {
            "global": {"scrape_interval": "15s", "evaluation_interval": "15s"},
            "scrape_configs": [
                {
                    "job_name": "bharatflow_api",
                    "static_configs": [{"targets": [f"{api_host}:8000"]}],
                    "metrics_path": "/metrics"
                },
                {
                    "job_name": "bharatflow_ml_monitor",
                    "static_configs": [{"targets": [f"{metrics_host}:8001"]}],
                    "metrics_path": "/metrics"
                }
            ],
            "alerting": {
                "alertmanagers": [{"static_configs": [{"targets": ["alertmanager:9093"]}]}]
            },
            "rule_files": ["bharatflow_alerts.yml"]
        }

    def generate_alert_rules(self) -> dict:
        return {
            "groups": [{
                "name": "bharatflow_ml_alerts",
                "rules": [
                    {
                        "alert": "ModelDriftDetected",
                        "expr": "bharatflow_model_drift_score > 3.0",
                        "for": "5m",
                        "labels": {"severity": "critical"},
                        "annotations": {"summary": "Model drift detected — auto-retraining triggered"}
                    },
                    {
                        "alert": "HighFraudRate",
                        "expr": "rate(bharatflow_fraud_detections_total[5m]) > 10",
                        "for": "2m",
                        "labels": {"severity": "warning"},
                        "annotations": {"summary": "Unusually high fraud rate detected"}
                    },
                    {
                        "alert": "HighInferenceLatency",
                        "expr": "histogram_quantile(0.99, bharatflow_inference_latency_seconds_bucket) > 0.1",
                        "for": "5m",
                        "labels": {"severity": "warning"},
                        "annotations": {"summary": "P99 inference latency > 100ms"}
                    }
                ]
            }]
        }


if __name__ == "__main__":
    print(f"BharatFlow — ML Monitoring Stack")
    print(f"Evidently: {HAS_EVIDENTLY}")
    print(f"Prometheus: {HAS_PROMETHEUS}")

    monitor = BharatFlowMLMonitor(port=8001)
    np.random.seed(42)
    ref_data = pd.DataFrame({
        "eta_mins": np.random.normal(30, 5, 1000),
        "surge": np.random.uniform(1, 2, 1000),
        "temperature": np.random.normal(28, 5, 1000)
    })
    curr_data = pd.DataFrame({
        "eta_mins": np.random.normal(42, 8, 500),  # drifted!
        "surge": np.random.uniform(1.5, 3, 500),
        "temperature": np.random.normal(28, 5, 500)
    })

    report = monitor.generate_evidently_drift_report(ref_data, curr_data)
    print(f"\nDrift report: detected={report['drift_detected']} | action={report['action']}")
    if "drifted_columns" in report:
        print(f"Drifted columns: {report['drifted_columns']}")

    monitor.simulate_metrics_stream(duration_secs=3)

    grafana = GrafanaDashboardGenerator()
    grafana.save_dashboard("./grafana_dashboard.json")

    prom = PrometheusConfig()
    alerts = prom.generate_alert_rules()
    print(f"\nPrometheus alert rules: {len(alerts['groups'][0]['rules'])} rules configured")
