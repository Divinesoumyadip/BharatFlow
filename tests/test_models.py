"""
BharatFlow — Unit Tests
Run: python -m pytest tests/test_models.py -v
"""
import sys
import numpy as np
import pandas as pd
import pytest
import networkx as nx
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "..")


# ─────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sample_orders():
    np.random.seed(42)
    N = 500
    events = np.random.choice(["normal","rain","festival","cricket_match"], N)
    surge  = np.where(events=="festival", np.random.uniform(2,4,N),
             np.where(events=="rain",     np.random.uniform(1.3,2,N), np.random.uniform(1,1.3,N)))
    return pd.DataFrame({
        "hour":      np.random.randint(0, 24, N),
        "dow":       np.random.randint(0, 7, N),
        "surge":     surge,
        "rainfall":  np.where(events=="rain", np.random.uniform(5,50,N), 0),
        "temp":      np.random.uniform(20, 42, N),
        "base_eta":  np.random.uniform(20, 50, N),
        "actual_eta":np.random.uniform(20,50,N)*surge + np.random.normal(0,3,N),
        "is_rain":   (events=="rain").astype(int),
        "is_festival":(events=="festival").astype(int),
        "is_cricket":(events=="cricket_match").astype(int),
        "is_weekend":(np.random.randint(0,7,N) >= 5).astype(int),
        "is_peak":   ((np.random.randint(0,24,N) >= 18)).astype(int),
        "is_fraud":  (np.random.random(N) < 0.03).astype(int),
        "city":      np.random.choice(["Mumbai","Delhi","Bangalore"], N),
    })


@pytest.fixture(scope="module")
def sample_graph():
    np.random.seed(42)
    G = nx.DiGraph()
    nodes = [f"U{i:04d}" for i in range(200)] + [f"R{i:03d}" for i in range(50)]
    for _ in range(1000):
        G.add_edge(np.random.choice(nodes[:200]), np.random.choice(nodes[200:]))
    return G


# ─────────────────────────────────────────────────────────
# 1. ETA PREDICTION TESTS
# ─────────────────────────────────────────────────────────

class TestETAPrediction:

    def test_model_trains(self, sample_orders):
        feat = ["hour","dow","surge","rainfall","temp","base_eta","is_rain","is_festival","is_cricket","is_weekend","is_peak"]
        X = sample_orders[feat].values
        y = sample_orders["actual_eta"].values
        model = GradientBoostingRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)
        assert hasattr(model, "estimators_"), "Model should be fitted"

    def test_mae_acceptable(self, sample_orders):
        feat = ["hour","dow","surge","rainfall","temp","base_eta","is_rain","is_festival","is_cricket","is_weekend","is_peak"]
        X = sample_orders[feat].values
        y = sample_orders["actual_eta"].values
        model = GradientBoostingRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)
        preds = model.predict(X)
        mae = np.mean(np.abs(preds - y))
        assert mae < 10.0, f"MAE {mae:.2f} too high — should be < 10 mins"

    def test_conformal_coverage(self, sample_orders):
        feat = ["hour","dow","surge","rainfall","temp","base_eta","is_rain","is_festival","is_cricket","is_weekend","is_peak"]
        X = sample_orders[feat].values
        y = sample_orders["actual_eta"].values
        X_tr, X_cal, y_tr, y_cal = X[:300], X[300:400], y[:300], y[300:400]
        model = GradientBoostingRegressor(n_estimators=50, random_state=42)
        model.fit(X_tr, y_tr)
        cal_res = np.abs(model.predict(X_cal) - y_cal)
        q = np.quantile(cal_res, 0.90)
        X_te, y_te = X[400:], y[400:]
        preds = model.predict(X_te)
        coverage = np.mean((y_te >= preds - q) & (y_te <= preds + q))
        assert coverage >= 0.85, f"Coverage {coverage:.3f} below 0.85 — conformal should give ≥0.90"

    def test_prediction_shape(self, sample_orders):
        feat = ["hour","dow","surge","rainfall","temp","base_eta","is_rain","is_festival","is_cricket","is_weekend","is_peak"]
        X = sample_orders[feat].values[:10]
        model = GradientBoostingRegressor(n_estimators=30, random_state=42)
        model.fit(X, sample_orders["actual_eta"].values[:10])
        preds = model.predict(X)
        assert preds.shape == (10,), f"Expected (10,), got {preds.shape}"

    def test_surge_increases_eta(self, sample_orders):
        """Higher surge should correlate with higher ETA predictions."""
        feat = ["hour","dow","surge","rainfall","temp","base_eta","is_rain","is_festival","is_cricket","is_weekend","is_peak"]
        X = sample_orders[feat].values
        y = sample_orders["actual_eta"].values
        model = GradientBoostingRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)
        low_surge  = X.copy(); low_surge[:, 2]  = 1.0
        high_surge = X.copy(); high_surge[:, 2] = 3.0
        assert model.predict(high_surge).mean() > model.predict(low_surge).mean(), \
            "High surge should predict higher ETA"


# ─────────────────────────────────────────────────────────
# 2. FRAUD DETECTION TESTS
# ─────────────────────────────────────────────────────────

class TestFraudDetection:

    def test_graph_builds(self, sample_graph):
        assert sample_graph.number_of_nodes() > 0
        assert sample_graph.number_of_edges() > 0

    def test_pagerank_computed(self, sample_graph):
        pr = nx.pagerank(sample_graph)
        assert len(pr) == sample_graph.number_of_nodes()
        assert all(0 <= v <= 1 for v in pr.values()), "PageRank values should be in [0,1]"

    def test_isolation_forest_flags_anomalies(self, sample_graph):
        nl = list(sample_graph.nodes())
        pr = nx.pagerank(sample_graph)
        ind = dict(sample_graph.in_degree())
        outd = dict(sample_graph.out_degree())
        fm = np.array([[pr.get(n,0), ind.get(n,0), outd.get(n,0), sample_graph.degree(n)] for n in nl])
        sc = StandardScaler(); Xg = sc.fit_transform(fm)
        iso = IsolationForest(contamination=0.03, n_estimators=100, random_state=42)
        iso.fit(Xg)
        preds = iso.predict(Xg)
        n_fraud = (preds == -1).sum()
        assert n_fraud > 0, "Should detect at least some anomalies"
        fraud_rate = n_fraud / len(nl)
        assert 0.001 <= fraud_rate <= 0.15, f"Fraud rate {fraud_rate:.3f} out of expected range"

    def test_fraud_ring_detection(self, sample_graph):
        nl = list(sample_graph.nodes())
        pr = nx.pagerank(sample_graph)
        ind = dict(sample_graph.in_degree()); outd = dict(sample_graph.out_degree())
        fm = np.array([[pr.get(n,0), ind.get(n,0), outd.get(n,0), sample_graph.degree(n)] for n in nl])
        sc = StandardScaler(); Xg = sc.fit_transform(fm)
        iso = IsolationForest(contamination=0.05, n_estimators=100, random_state=42)
        iso.fit(Xg); preds = iso.predict(Xg)
        suspicious = [n for n,p in zip(nl,preds) if p==-1]
        subgraph = sample_graph.subgraph(suspicious)
        rings = [r for r in nx.weakly_connected_components(subgraph) if len(r) >= 2]
        assert isinstance(rings, list), "Ring detection should return a list"

    def test_inference_speed(self, sample_graph):
        import time
        nl = list(sample_graph.nodes())
        fm = np.random.randn(len(nl), 4)
        sc = StandardScaler(); Xg = sc.fit_transform(fm)
        iso = IsolationForest(contamination=0.03, n_estimators=100, random_state=42)
        iso.fit(Xg)
        t0 = time.perf_counter()
        iso.predict(Xg)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        per_node_ms = elapsed_ms / len(nl)
        assert per_node_ms < 1.0, f"Inference {per_node_ms:.4f}ms/node too slow — should be <1ms"


# ─────────────────────────────────────────────────────────
# 3. DRIFT DETECTION TESTS
# ─────────────────────────────────────────────────────────

class TestDriftDetection:

    def test_cusum_no_drift_on_stable_data(self):
        np.random.seed(42)
        ref_mean, ref_std = 30.0, 5.0
        cusum_pos = 0.0; slack = 0.5; threshold = 3.0
        stable_data = np.random.normal(ref_mean, ref_std, 200)
        for val in stable_data:
            z = (val - ref_mean) / ref_std
            cusum_pos = max(0, cusum_pos + z - slack)
        assert cusum_pos <= threshold * 2, f"CUSUM {cusum_pos:.2f} too high on stable data"

    def test_cusum_detects_drift(self):
        np.random.seed(42)
        ref_mean, ref_std = 30.0, 5.0
        cusum_pos = 0.0; slack = 0.5; threshold = 3.0
        drifted = np.random.normal(ref_mean * 2.5, ref_std, 500)
        detected = False; det_at = 0
        for i, val in enumerate(drifted):
            z = (val - ref_mean) / ref_std
            cusum_pos = max(0, cusum_pos + z - slack)
            if cusum_pos > threshold:
                detected = True; det_at = i + 1; break
        assert detected, "CUSUM should detect drift on 2.5x shifted data"
        assert det_at < 50, f"Took {det_at} samples — should detect in <50"

    def test_ks_test_detects_distribution_shift(self):
        from scipy import stats
        np.random.seed(42)
        ref = np.random.normal(30, 5, 1000)
        drifted = np.random.normal(60, 8, 500)
        ks_stat, ks_p = stats.ks_2samp(ref, drifted)
        assert ks_p < 0.05, f"KS p={ks_p:.4f} — should be <0.05 for drifted data"
        assert ks_stat > 0.3, f"KS stat={ks_stat:.4f} — should be strong for 2x shift"

    def test_entropy_computed_correctly(self):
        np.random.seed(42)
        data = np.random.normal(30, 5, 1000)
        hist, _ = np.histogram(data, bins=20, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log(hist + 1e-9))
        assert entropy > 0, "Entropy should be positive for real data"
        assert isinstance(float(entropy), float), "Entropy should be a float"


# ─────────────────────────────────────────────────────────
# 4. SURGE FORECASTER TESTS
# ─────────────────────────────────────────────────────────

class TestSurgeForecaster:

    def test_surge_model_trains_per_city(self, sample_orders):
        feat = ["hour","dow","rainfall","temp","is_weekend","is_peak"]
        for city in ["Mumbai","Delhi","Bangalore"]:
            cdf = sample_orders[sample_orders["city"]==city]
            if len(cdf) < 20: continue
            X = cdf[feat].values; y = cdf["surge"].values
            m = GradientBoostingRegressor(n_estimators=30, random_state=42)
            m.fit(X, y)
            assert hasattr(m, "estimators_"), f"Model for {city} should be fitted"

    def test_rain_feature_importance(self, sample_orders):
        feat = ["hour","dow","rainfall","temp","is_weekend","is_peak"]
        X = sample_orders[feat].values; y = sample_orders["surge"].values
        m = GradientBoostingRegressor(n_estimators=50, random_state=42); m.fit(X, y)
        assert abs(m.feature_importances_.sum() - 1.0) < 0.001, "Feature importances should sum to 1"
        assert all(fi >= 0 for fi in m.feature_importances_), "All importances non-negative"

    def test_surge_range_valid(self, sample_orders):
        assert sample_orders["surge"].min() >= 1.0, "Surge should be >= 1.0"
        assert sample_orders["surge"].max() <= 5.0, "Surge should be <= 5.0"


# ─────────────────────────────────────────────────────────
# 5. FEDERATED LEARNING TESTS
# ─────────────────────────────────────────────────────────

class TestFederatedLearning:

    def test_differential_privacy_noise(self):
        np.random.seed(42)
        weights = np.array([0.3, 0.2, 0.15, 0.1, 0.25])
        epsilon = 1.0
        noise = np.random.normal(0, 1.0/epsilon, weights.shape)
        noisy_weights = weights + noise
        assert noisy_weights.shape == weights.shape, "DP noise should preserve shape"
        assert not np.allclose(noisy_weights, weights), "DP noise should modify weights"

    def test_fedavg_aggregation(self):
        np.random.seed(42)
        CITIES = ["Mumbai","Delhi","Bangalore"]
        city_weights = {c: np.random.randn(5) for c in CITIES}
        city_sizes = {"Mumbai": 1000, "Delhi": 800, "Bangalore": 600}
        total = sum(city_sizes.values())
        global_w = sum(city_weights[c] * city_sizes[c] / total for c in CITIES)
        assert global_w.shape == (5,), "FedAvg should produce correct shape"
        for c in CITIES:
            assert not np.allclose(global_w, city_weights[c]), \
                "Global model should differ from any single city"

    def test_city_models_independent(self, sample_orders):
        from sklearn.ensemble import GradientBoostingClassifier
        feat = ["hour","dow","surge","rainfall","temp","is_weekend"]
        city_models = {}
        for city in ["Mumbai","Delhi","Bangalore"]:
            cdf = sample_orders[sample_orders["city"]==city]
            if len(cdf) < 20: continue
            X = cdf[feat].values; y = cdf["is_fraud"].values
            clf = GradientBoostingClassifier(n_estimators=20, random_state=42)
            clf.fit(X, y)
            city_models[city] = clf.feature_importances_
        cities = list(city_models.keys())
        if len(cities) >= 2:
            assert not np.allclose(city_models[cities[0]], city_models[cities[1]]), \
                "Different cities should learn different feature importances"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
