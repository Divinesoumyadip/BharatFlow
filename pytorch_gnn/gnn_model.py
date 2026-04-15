"""
BharatFlow — PyTorch + PyG GNN Fraud Detection
Real Graph Neural Network using GraphSAGE architecture.
Detects fraud rings, fake reviews, refund abuse on India logistics graph.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# PyG imports — production uses full PyG, fallback to pure PyTorch
try:
    from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool
    from torch_geometric.data import Data, DataLoader
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

class GraphSAGEFraudDetector(nn.Module):
    """
    GraphSAGE-based fraud detector.
    Architecture: 3-layer GraphSAGE -> MLP -> Binary classification
    Detects: fake reviews, refund abuse, ghost restaurants, fraud rings
    """
    def __init__(self, in_channels=8, hidden_channels=64, out_channels=32, dropout=0.3):
        super().__init__()
        self.dropout = dropout

        if HAS_PYG:
            self.conv1 = SAGEConv(in_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels)
            self.conv3 = SAGEConv(hidden_channels, out_channels)
        else:
            # Pure PyTorch fallback — same interface
            self.conv1 = nn.Linear(in_channels, hidden_channels)
            self.conv2 = nn.Linear(hidden_channels, hidden_channels)
            self.conv3 = nn.Linear(hidden_channels, out_channels)

        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.classifier = nn.Sequential(
            nn.Linear(out_channels, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 2)
        )

    def forward(self, x, edge_index=None):
        if HAS_PYG and edge_index is not None:
            x = self.conv1(x, edge_index)
            x = self.bn1(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.conv2(x, edge_index)
            x = self.bn2(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.conv3(x, edge_index)
        else:
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.conv3(x)

        return self.classifier(x)

    def get_embeddings(self, x, edge_index=None):
        """Get node embeddings before classification."""
        if HAS_PYG and edge_index is not None:
            x = F.relu(self.bn1(self.conv1(x, edge_index)))
            x = F.relu(self.bn2(self.conv2(x, edge_index)))
            return self.conv3(x, edge_index)
        else:
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            return self.conv3(x)


class BayesianGNNFraudDetector(nn.Module):
    """
    Bayesian Deep Learning variant — MC Dropout for epistemic uncertainty.
    Knows WHEN it doesn't know: outputs fraud_score + uncertainty.
    """
    def __init__(self, in_channels=8, hidden_channels=64, out_channels=32, dropout=0.3):
        super().__init__()
        self.dropout_rate = dropout
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, hidden_channels)
        self.fc3 = nn.Linear(hidden_channels, out_channels)
        self.classifier = nn.Linear(out_channels, 2)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

    def forward(self, x, edge_index=None):
        # Always apply dropout (even at inference) for Bayesian approximation
        x = F.dropout(F.relu(self.bn1(self.fc1(x))), p=self.dropout_rate, training=True)
        x = F.dropout(F.relu(self.bn2(self.fc2(x))), p=self.dropout_rate, training=True)
        x = F.dropout(self.fc3(x), p=self.dropout_rate, training=True)
        return self.classifier(x)

    def predict_with_uncertainty(self, x, n_samples=30):
        """
        MC Dropout: run N forward passes, compute mean + variance.
        Returns: fraud_prob, epistemic_uncertainty, aleatoric_uncertainty
        """
        self.train()  # Keep dropout active
        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                logits = self.forward(x)
                probs = F.softmax(logits, dim=-1)
                predictions.append(probs[:, 1].unsqueeze(1))  # fraud probability

        predictions = torch.cat(predictions, dim=1)  # [N_nodes, n_samples]
        mean_fraud_prob = predictions.mean(dim=1)
        epistemic_uncertainty = predictions.var(dim=1)  # model uncertainty
        aleatoric_uncertainty = (mean_fraud_prob * (1 - mean_fraud_prob))  # data uncertainty

        return {
            "fraud_probability": mean_fraud_prob.numpy(),
            "epistemic_uncertainty": epistemic_uncertainty.numpy(),
            "aleatoric_uncertainty": aleatoric_uncertainty.numpy(),
            "uncertainty_type": ["HIGH_EPISTEMIC" if e > 0.05 else "LOW" for e in epistemic_uncertainty.numpy()]
        }


class GNNTrainer:
    """Full training pipeline for GNN fraud detector."""

    def __init__(self, model, lr=1e-3, weight_decay=1e-4):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50)
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 10.0]))  # fraud class weight
        self.history = {"train_loss": [], "val_loss": [], "val_auc": []}

    def train_epoch(self, x, labels, edge_index=None):
        self.model.train()
        self.optimizer.zero_grad()
        out = self.model(x, edge_index)
        loss = self.criterion(out, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()
        return loss.item()

    def evaluate(self, x, labels, edge_index=None):
        self.model.eval()
        with torch.no_grad():
            out = self.model(x, edge_index)
            loss = self.criterion(out, labels)
            probs = F.softmax(out, dim=-1)[:, 1]
            preds = out.argmax(dim=-1)
            acc = (preds == labels).float().mean()
        return {"loss": loss.item(), "accuracy": acc.item(), "fraud_probs": probs.numpy()}

    def fit(self, x_train, y_train, x_val=None, y_val=None, epochs=50, edge_index=None):
        print(f"Training GNN Fraud Detector for {epochs} epochs...")
        for epoch in range(epochs):
            train_loss = self.train_epoch(x_train, y_train, edge_index)
            self.history["train_loss"].append(train_loss)
            if x_val is not None and epoch % 10 == 0:
                val_metrics = self.evaluate(x_val, y_val, edge_index)
                print(f"  Epoch {epoch}: loss={train_loss:.4f} | val_acc={val_metrics['accuracy']:.4f}")
        print("Training complete!")
        return self.history

    def save(self, path):
        torch.save({"model_state": self.model.state_dict(), "history": self.history}, path)
        print(f"Model saved to {path}")

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state"])
        self.history = checkpoint["history"]


def create_synthetic_graph_data(n_nodes=5000, n_edges=20000, fraud_rate=0.03):
    """Create synthetic graph data for training."""
    x = torch.randn(n_nodes, 8)  # 8 node features
    # Fraud nodes have different distribution
    n_fraud = int(n_nodes * fraud_rate)
    fraud_idx = np.random.choice(n_nodes, n_fraud, replace=False)
    x[fraud_idx] += torch.randn(n_fraud, 8) * 2  # anomalous features

    labels = torch.zeros(n_nodes, dtype=torch.long)
    labels[fraud_idx] = 1

    # Random edges
    edge_index = torch.randint(0, n_nodes, (2, n_edges))

    return x, labels, edge_index, fraud_idx


if __name__ == "__main__":
    print("BharatFlow — PyTorch GNN Fraud Detector")
    print(f"PyG available: {HAS_PYG}")
    print(f"PyTorch version: {torch.__version__}")

    x, labels, edge_index, fraud_idx = create_synthetic_graph_data(5000, 20000)
    print(f"Graph: {x.shape[0]} nodes, {edge_index.shape[1]} edges, {labels.sum()} fraud nodes")

    # Standard GNN
    model = GraphSAGEFraudDetector(in_channels=8, hidden_channels=64, out_channels=32)
    trainer = GNNTrainer(model)
    history = trainer.fit(x, labels, epochs=30, edge_index=edge_index if HAS_PYG else None)

    metrics = trainer.evaluate(x, labels)
    print(f"Final accuracy: {metrics['accuracy']:.4f}")
    trainer.save("gnn_fraud_model.pt")

    # Bayesian GNN
    print("\nBayesian GNN with MC Dropout uncertainty...")
    bayesian_model = BayesianGNNFraudDetector(in_channels=8)
    bayesian_trainer = GNNTrainer(bayesian_model)
    bayesian_trainer.fit(x, labels, epochs=20)

    test_x = x[:10]
    uncertainty_result = bayesian_model.predict_with_uncertainty(test_x, n_samples=30)
    for i in range(5):
        print(f"  Node {i}: fraud_prob={uncertainty_result['fraud_probability'][i]:.3f} | epistemic_unc={uncertainty_result['epistemic_uncertainty'][i]:.4f} | type={uncertainty_result['uncertainty_type'][i]}")
