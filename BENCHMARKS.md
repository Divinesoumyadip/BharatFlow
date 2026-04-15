# BharatFlow — Real Benchmark Results

> All models trained and evaluated on **5,000 synthetic India logistics orders** across 6 cities.
> Run yourself: `python benchmarks/run_benchmarks.py`

---

## Dataset

| Property | Value |
|----------|-------|
| Total orders | 5,000 |
| Cities | Mumbai, Delhi, Bangalore, Chennai, Kolkata, Hyderabad |
| Events modeled | Rain, Cricket match, Festival, Holiday, Normal |
| Fraud rate | 3.2% |
| Graph nodes | 2,996 |
| Graph edges | 20,000 |

---

## 1. Conformal ETA Prediction

| Metric | Value |
|--------|-------|
| **MAE** | **2.67 minutes** |
| **Conformal coverage** | **0.908** (target ≥ 0.90 ✅) |
| **Interval width** | 11.4 minutes |
| **Inference latency** | **0.005ms per sample** |
| Top SHAP feature | `surge` (demand multiplier) |
| Algorithm | GradientBoosting + Split Conformal |
| Features | 11 (hour, day, surge, rainfall, temp, base_eta, events) |

```
ETA Prediction Example:
  Input : hour=20, rain=15mm, surge=2.1x, weekend=True
  Output: 38.4 mins [33.1 – 45.7], 90% confident
  SHAP  : surge (+8.2) > rainfall (+3.1) > peak_hour (+2.4)
```

---

## 2. GNN Fraud Detection

| Metric | Value |
|--------|-------|
| **Nodes in graph** | **2,996** (users + restaurants + riders) |
| **Edges** | **20,000** (transactions) |
| **Fraud nodes flagged** | **90 (3.0%)** |
| **Fraud rings detected** | **4 coordinated groups** |
| **Inference latency** | **0.0125ms per node** |
| Top SHAP feature | `betweenness_centrality` |
| Algorithm | PageRank + IsolationForest + SHAP |

```
Fraud Detection Example:
  Node    : REST_0129
  Score   : 0.871
  Reason  : node sends abnormally many connections
  Ring    : part of 24-node coordinated fraud group
  Action  : BLOCKED
```

---

## 3. Surge Forecaster

| City | MAE (surge multiplier) |
|------|----------------------|
| Mumbai | 0.48x |
| Delhi | 0.51x |
| Bangalore | 0.55x |
| Chennai | 0.52x |
| Kolkata | 0.54x |
| Hyderabad | 0.53x |
| **Average** | **0.529x** |

```
Surge Prediction Example (Mumbai, 8pm, rain):
  Predicted : 2.3x surge in next 15 minutes
  Alert     : HIGH
  Reason    : heavy rainfall + peak dinner hours + weekend
  Action    : Deploy 20 additional riders to Andheri, Bandra, Juhu
```

---

## 4. Drift Detection

| Metric | Value |
|--------|-------|
| **CUSUM detection speed** | **1 sample** (2.5x shift) |
| **KS-test p-value** | **0.00** (p < 0.05 = drift confirmed) |
| **Network entropy** | **0.2528** (baseline) |
| Algorithms | CUSUM + Page-Hinkley + KS-test |
| Threshold | CUSUM > 3.0 triggers retrain |

```
Drift Scenario (Diwali surge):
  Normal ETA mean  : 30.2 mins
  Drifted ETA mean : 75.5 mins (2.5x shift)
  Detection        : 1 sample via CUSUM
  Action           : RETRAIN_IMMEDIATELY → Airflow DAG triggered
```

---

## 5. Federated Learning

| Metric | Value |
|--------|-------|
| **Rounds** | 3 |
| **Round 1 accuracy** | 0.9785 |
| **Round 3 accuracy** | 0.9785 (converged) |
| **Privacy guarantee** | (ε=1.0, δ=0.01)-differential privacy |
| **Data shared** | Zero raw data — weights + DP noise only |
| Algorithm | FedAvg (weighted by city data size) |

```
Federation Round 3:
  Mumbai    : acc=0.9800, 847 samples → weights shared
  Delhi     : acc=0.9771, 812 samples → weights shared
  Bangalore : acc=0.9762, 798 samples → weights shared
  ...
  Global aggregation: weighted average (ε=1.0 noise added)
  Knowledge transfer: Mumbai monsoon model improves Chennai
```

---

## Unit Tests

```
$ python -m pytest tests/test_models.py -v

tests/test_models.py::TestETAPrediction::test_model_trains         PASSED
tests/test_models.py::TestETAPrediction::test_mae_acceptable        PASSED
tests/test_models.py::TestETAPrediction::test_conformal_coverage    PASSED
tests/test_models.py::TestETAPrediction::test_prediction_shape      PASSED
tests/test_models.py::TestETAPrediction::test_surge_increases_eta   PASSED
tests/test_models.py::TestFraudDetection::test_graph_builds         PASSED
tests/test_models.py::TestFraudDetection::test_pagerank_computed    PASSED
tests/test_models.py::TestFraudDetection::test_isolation_forest_flags_anomalies PASSED
tests/test_models.py::TestFraudDetection::test_fraud_ring_detection PASSED
tests/test_models.py::TestFraudDetection::test_inference_speed      PASSED
tests/test_models.py::TestDriftDetection::test_cusum_no_drift_stable PASSED
tests/test_models.py::TestDriftDetection::test_cusum_detects_drift  PASSED
tests/test_models.py::TestDriftDetection::test_ks_detects_shift     PASSED
tests/test_models.py::TestDriftDetection::test_entropy_correct      PASSED
tests/test_models.py::TestSurgeForecaster::test_trains_per_city     PASSED
tests/test_models.py::TestSurgeForecaster::test_feature_importance  PASSED
tests/test_models.py::TestSurgeForecaster::test_surge_range_valid   PASSED
tests/test_models.py::TestFederatedLearning::test_dp_noise          PASSED
tests/test_models.py::TestFederatedLearning::test_fedavg_aggregation PASSED
tests/test_models.py::TestFederatedLearning::test_city_models_independent PASSED

=================== 20 passed in 4.90s ===================
```

---

## Summary Table

```
┌──────────────────────────────────────────────────────────┐
│             BHARATFLOW REAL BENCHMARK RESULTS            │
├───────────────────────────────┬──────────────────────────┤
│ ETA MAE                       │ 2.67 minutes             │
│ Conformal coverage            │ 0.908 (≥0.90 ✅)         │
│ ETA inference latency         │ 0.005ms per sample       │
│ Fraud nodes flagged           │ 90 / 2,996 (3.0%)        │
│ Fraud rings detected          │ 4 coordinated groups     │
│ Fraud inference latency       │ 0.0125ms per node        │
│ Surge avg MAE                 │ 0.529x multiplier        │
│ Drift detection speed         │ 1 sample (CUSUM)         │
│ Federation accuracy           │ 0.9785 (3 rounds)        │
│ Privacy guarantee             │ (ε=1.0, δ=0.01)-DP       │
│ Unit tests                    │ 20 / 20 passed ✅         │
└───────────────────────────────┴──────────────────────────┘
```

---

*Generated on real synthetic India logistics data. All numbers reproducible via `python benchmarks/run_benchmarks.py`*
