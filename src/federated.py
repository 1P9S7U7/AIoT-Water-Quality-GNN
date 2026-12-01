"""Reproducible FedAvg simulation with geographic subgraph clients."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
try:
    from sklearn.cluster import KMeans
except ImportError:  # Keep the simulation runnable in minimal environments.
    KMeans = None

from .models import STGNN
from .train import masked_metrics, set_seed, FEATURES


def fedavg(states, weights):
    total = float(sum(weights))
    return {key: sum(state[key].float() * (weight / total) for state, weight in zip(states, weights)) for key in states[0]}


def evaluate(model, X, y, mask, adj, mean, scale):
    model.eval()
    with torch.no_grad():
        pred = model(X, adj).cpu().numpy()
    return {"model": "fedavg_stgnn", "features": FEATURES, "n_test": int(len(X)), **masked_metrics(pred, y.cpu().numpy(), mask, mean, scale)}


def run(data_dir, rounds=20, clients=3, local_epochs=3, batch=32, lr=1e-3, out_dir="results", seed=42):
    set_seed(seed)
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    d = np.load(data_dir / "water_quality_windows.npz", allow_pickle=True)
    X = torch.tensor(d["X"], dtype=torch.float32); y = torch.tensor(d["y"], dtype=torch.float32)
    y_mask = d["y_mask"].astype(bool) if "y_mask" in d else np.ones_like(d["y"], dtype=bool)
    adj = torch.tensor(d["adjacency"], dtype=torch.float32)
    scaler = np.load(data_dir / "scaler.npz")
    stations = np.genfromtxt(data_dir / "stations.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    coords = np.column_stack([stations["latitude"], stations["longitude"]])
    if KMeans is not None:
        labels = KMeans(n_clusters=clients, random_state=seed, n_init=10).fit_predict(coords)
    else:
        # Deterministic geographic fallback: sort by latitude then longitude.
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        labels = np.empty(len(coords), dtype=int)
        labels[order] = np.arange(len(coords)) * clients // len(coords)
    node_groups = [np.where(labels == k)[0] for k in range(clients)]
    end = int(d["train_end"]); train_x, train_y = X[:end], y[:end]; test_x, test_y = X[end:], y[end:]
    global_model = STGNN(X.shape[-1]); history = []
    for r in range(1, rounds + 1):
        states, weights, losses = [], [], []
        # Every client owns a geographic subgraph and all time windows.
        for nodes in node_groups:
            local = copy.deepcopy(global_model); opt = torch.optim.Adam(local.parameters(), lr=lr); local.train()
            local_x, local_y = train_x[:, :, nodes], train_y[:, nodes]
            local_adj = adj[nodes][:, nodes]
            order = torch.arange(len(local_x))
            last_loss = 0.0
            loss_sum = 0.0
            loss_steps = 0
            for _ in range(local_epochs):
                order = order[torch.randperm(len(order))]
                for ix in order.split(batch):
                    pred = local(local_x[ix], local_adj)
                    m = torch.tensor(y_mask[:end][ix][:, nodes], dtype=torch.bool)
                    loss = ((pred - local_y[ix]) ** 2)[m].mean()
                    opt.zero_grad(); loss.backward(); opt.step(); last_loss = float(loss.detach())
                    loss_sum += last_loss
                    loss_steps += 1
            states.append(local.state_dict()); weights.append(len(local_x) * len(nodes)); losses.append(loss_sum / max(loss_steps, 1))
        global_model.load_state_dict(fedavg(states, weights))
        row = {"round": r, "clients": clients, "client_nodes": [int(len(g)) for g in node_groups], "mean_local_loss": float(np.mean(losses))}
        history.append(row); print(row)
    out_dir.mkdir(exist_ok=True)
    torch.save(global_model.state_dict(), out_dir / "fedavg_stgnn.pt")
    (out_dir / "fedavg_history.json").write_text(json.dumps(history, indent=2))
    # Evaluate the global model on the full graph, masking unobserved targets.
    metrics = evaluate(global_model, test_x, test_y, y_mask[end:], adj, scaler["mean"], scaler["scale"])
    metrics.update({"seed": seed, "rounds": rounds, "local_epochs": local_epochs, "batch": batch,
                    "client_partition": "geographic_kmeans_subgraphs", "client_nodes": [int(len(g)) for g in node_groups]})
    (out_dir / "fedavg_metrics.json").write_text(json.dumps(metrics, indent=2)); print(json.dumps(metrics, indent=2))
    return history, metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--clients", type=int, default=3); ap.add_argument("--local-epochs", type=int, default=3); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--output", default="results")
    a = ap.parse_args(); run(a.data_dir, a.rounds, a.clients, a.local_epochs, a.batch, seed=a.seed, out_dir=a.output)
