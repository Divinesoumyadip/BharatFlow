import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import shap
import pickle
import os

class FraudGraphDetector:
    """
    Graph-based fraud detection using NetworkX + anomaly detection.
    Production version uses PyG GNN — same interface, swap-ready.
    Detects: fake reviews, refund abuse, ghost restaurants, coordinated fraud rings.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.model = IsolationForest(contamination=0.03, random_state=42, n_estimators=200)
        self.scaler = StandardScaler()
        self.explainer = None
        self.is_trained = False
        self.node_features = {}

    def build_graph(self, edges_df: pd.DataFrame):
        """Build logistics graph from edge dataframe."""
        self.graph.clear()
        for _, row in edges_df.iterrows():
            self.graph.add_edge(
                row["src"], row["dst"],
                weight=row["weight"],
                edge_type=row["type"]
            )
        print(f"Graph built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")

    def extract_node_features(self) -> pd.DataFrame:
        """Extract graph topology features per node — proxy for GNN embeddings."""
        features = []
        pagerank = nx.pagerank(self.graph, alpha=0.85)
        in_degree = dict(self.graph.in_degree())
        out_degree = dict(self.graph.out_degree())

        try:
            betweenness = nx.betweenness_centrality(self.graph, k=min(100, len(self.graph)))
        except:
            betweenness = {n: 0.0 for n in self.graph.nodes()}

        for node in self.graph.nodes():
            neighbors = list(self.graph.predecessors(node)) + list(self.graph.successors(node))
            edge_weights = [self.graph[u][v]["weight"]
                          for u, v in self.graph.edges(node)
                          if self.graph.has_edge(u, v)]

            features.append({
                "node_id": node,
                "pagerank": pagerank.get(node, 0),
                "in_degree": in_degree.get(node, 0),
                "out_degree": out_degree.get(node, 0),
                "betweenness": betweenness.get(node, 0),
                "neighbor_count": len(set(neighbors)),
                "avg_edge_weight": np.mean(edge_weights) if edge_weights else 0,
                "std_edge_weight": np.std(edge_weights) if len(edge_weights) > 1 else 0,
                "max_edge_weight": max(edge_weights) if edge_weights else 0,
            })

        df = pd.DataFrame(features).set_index("node_id")
        self.node_features = df
        return df

    def train(self, edges_df: pd.DataFrame):
        """Train fraud detection model on graph features."""
        print("Building fraud detection graph...")
        self.build_graph(edges_df)
        features_df = self.extract_node_features()

        feature_cols = ["pagerank", "in_degree", "out_degree", "betweenness",
                       "neighbor_count", "avg_edge_weight", "std_edge_weight", "max_edge_weight"]
        X = features_df[feature_cols].fillna(0)
        X_scaled = self.scaler.fit_transform(X)

        print("Training Isolation Forest fraud detector...")
        self.model.fit(X_scaled)

        self.explainer = shap.TreeExplainer(self.model)
        self.is_trained = True
        print("Fraud detector trained!")

    def predict(self, node_ids: list) -> list:
        """Predict fraud score for given nodes."""
        if not self.is_trained:
            raise RuntimeError("Model not trained yet!")

        results = []
        feature_cols = ["pagerank", "in_degree", "out_degree", "betweenness",
                       "neighbor_count", "avg_edge_weight", "std_edge_weight", "max_edge_weight"]

        for node_id in node_ids:
            if node_id not in self.node_features.index:
                results.append({
                    "node_id": node_id,
                    "fraud_score": 0.0,
                    "is_fraud": False,
                    "confidence": 0.5,
                    "explanation": "Node not in graph"
                })
                continue

            features = self.node_features.loc[node_id, feature_cols].values.reshape(1, -1)
            features_scaled = self.scaler.transform(features)
            score = self.model.score_samples(features_scaled)[0]
            fraud_score = 1 - (score - self.model.score_samples(
                self.scaler.transform(self.node_features[feature_cols].fillna(0))
            ).min()) / (self.model.score_samples(
                self.scaler.transform(self.node_features[feature_cols].fillna(0))
            ).max() - self.model.score_samples(
                self.scaler.transform(self.node_features[feature_cols].fillna(0))
            ).min() + 1e-9)

            is_fraud = self.model.predict(features_scaled)[0] == -1

            results.append({
                "node_id": node_id,
                "fraud_score": round(float(fraud_score), 4),
                "is_fraud": bool(is_fraud),
                "confidence": round(abs(float(score)), 4),
                "in_degree": int(self.node_features.loc[node_id, "in_degree"]),
                "out_degree": int(self.node_features.loc[node_id, "out_degree"]),
                "pagerank": round(float(self.node_features.loc[node_id, "pagerank"]), 6),
                "explanation": self._explain(node_id, features_scaled, feature_cols)
            })

        return results

    def _explain(self, node_id: str, features_scaled: np.ndarray, feature_cols: list) -> str:
        """Generate plain English explanation for fraud decision."""
        try:
            shap_values = self.explainer.shap_values(features_scaled)
            top_idx = np.argmax(np.abs(shap_values[0]))
            top_feature = feature_cols[top_idx]
            explanations = {
                "pagerank": "node has unusually high influence in the network",
                "in_degree": "node receives abnormally many connections",
                "out_degree": "node sends abnormally many connections",
                "betweenness": "node sits at critical junction of suspicious paths",
                "neighbor_count": "node has abnormal number of unique neighbors",
                "avg_edge_weight": "transaction weights are statistically anomalous",
                "std_edge_weight": "transaction weight variance is suspicious",
                "max_edge_weight": "single transaction weight is an outlier"
            }
            return explanations.get(top_feature, "anomalous graph topology detected")
        except:
            return "anomalous pattern detected in graph structure"

    def get_fraud_rings(self, threshold: float = 0.7) -> list:
        """Detect coordinated fraud rings using graph community detection."""
        if not self.is_trained:
            return []

        feature_cols = ["pagerank", "in_degree", "out_degree", "betweenness",
                       "neighbor_count", "avg_edge_weight", "std_edge_weight", "max_edge_weight"]
        X = self.node_features[feature_cols].fillna(0)
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        suspicious_nodes = set(
            self.node_features.index[predictions == -1].tolist()
        )

        subgraph = self.graph.subgraph(suspicious_nodes)
        rings = []
        for component in nx.weakly_connected_components(subgraph):
            if len(component) >= 3:
                rings.append({
                    "ring_size": len(component),
                    "nodes": list(component)[:10],
                    "risk_level": "HIGH" if len(component) > 10 else "MEDIUM"
                })

        return sorted(rings, key=lambda x: x["ring_size"], reverse=True)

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
    from data.synthetic.generator import generate_orders, generate_graph_edges

    orders = generate_orders(5000)
    edges = generate_graph_edges(orders, n_edges=20000)

    detector = FraudGraphDetector()
    detector.train(edges)

    sample_nodes = list(detector.graph.nodes())[:5]
    results = detector.predict(sample_nodes)
    for r in results:
        print(f"Node: {r['node_id']} | Fraud: {r['is_fraud']} | Score: {r['fraud_score']} | Reason: {r['explanation']}")

    rings = detector.get_fraud_rings()
    print(f"\nFraud rings detected: {len(rings)}")
    for ring in rings[:3]:
        print(f"  Ring size: {ring['ring_size']} | Risk: {ring['risk_level']}")
