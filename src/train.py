"""Train centralized models with masked metrics in scaled and original units."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .models import GRUBaseline, STGNN

FEATURES = ["pH", "DO", "CODMn", "NH4N"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def masked_metrics(pred, true, mask, mean, scale):
    pred = np.asarray(pred)
    true = np.asarray(true)
    mask = np.asarray(mask, dtype=bool)
    err = pred - true
    flat_err = err[mask]
    flat_true = true[mask]
    flat_pred = pred[mask]
    mae = np.mean(np.abs(flat_err))
    rmse = np.sqrt(np.mean(flat_err**2))
    ss_tot = np.sum((flat_true - np.mean(flat_true)) ** 2)
    r2 = 1.0 - np.sum(flat_err**2) / max(ss_tot, 1e-12)
    per_mae, per_rmse, per_r2, per_hae = [], [], [], []
    for f in range(true.shape[-1]):
        m = mask[..., f]
        e = err[..., f][m]
        t = true[..., f][m]
        per_mae.append(float(np.mean(np.abs(e))))
        per_rmse.append(float(np.sqrt(np.mean(e**2))))
        per_hae.append(float(np.max(np.abs(e))))
        per_r2.append(float(1.0 - np.sum(e**2) / max(np.sum((t - t.mean()) ** 2), 1e-12)))
    pred_orig = pred * scale + mean
    true_orig = true * scale + mean
    err_orig = pred_orig - true_orig
    orig = err_orig[mask]
    return {
        "mae_scaled": float(mae), "rmse_scaled": float(rmse), "r2_scaled": float(r2),
        "hae_scaled": float(np.max(np.abs(flat_err))),
        "mae_per_feature_scaled": per_mae, "rmse_per_feature_scaled": per_rmse,
        "r2_per_feature_scaled": per_r2, "hae_per_feature_scaled": per_hae,
        "mae_original": float(np.mean(np.abs(orig))),
        "rmse_original": float(np.sqrt(np.mean(orig**2))),
        "hae_original": float(np.max(np.abs(orig))),
        "mae_per_feature_original": [float(np.mean(np.abs(err_orig[..., f][mask[..., f]]))) for f in range(true.shape[-1])],
        "rmse_per_feature_original": [float(np.sqrt(np.mean(err_orig[..., f][mask[..., f]]**2))) for f in range(true.shape[-1])],
        "hae_per_feature_original": [float(np.max(np.abs(err_orig[..., f][mask[..., f]]))) for f in range(true.shape[-1])],
    }


def run(data_dir, model_name="stgnn", epochs=20, lr=1e-3, batch=32, out_dir="results", seed=42):
    set_seed(seed)
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    d = np.load(data_dir / "water_quality_windows.npz", allow_pickle=True)
    X = torch.tensor(d["X"], dtype=torch.float32)
    y = torch.tensor(d["y"], dtype=torch.float32)
    mask = d["y_mask"].astype(bool) if "y_mask" in d else np.ones_like(d["y"], dtype=bool)
    adj = torch.tensor(d["adjacency"], dtype=torch.float32)
    scaler = np.load(data_dir / "scaler.npz")
    end = int(d["train_end"])
    trainX, trainy = X[:end], y[:end]
    testX, testy = X[end:], y[end:]
    model = STGNN(X.shape[-1]) if model_name == "stgnn" else GRUBaseline(X.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        order = torch.randperm(len(trainX))
        total = 0.0
        for ix in order.split(batch):
            pred = model(trainX[ix], adj)
            target_mask = torch.tensor(mask[:end][ix], dtype=torch.bool)
            loss = ((pred - trainy[ix]) ** 2)[target_mask].mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(ix)
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"epoch={epoch + 1} train_masked_mse={total / len(trainX):.6f}")
    model.eval()
    with torch.no_grad():
        pred = model(testX, adj).numpy()
    metrics = masked_metrics(pred, testy.numpy(), mask[end:], scaler["mean"], scaler["scale"])
    result = {"model": model_name, "seed": seed, "epochs": epochs, "batch": batch, "features": FEATURES,
              "n_train": len(trainX), "n_test": len(testX), **metrics}
    out_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out_dir / f"{model_name}.pt")
    (out_dir / f"{model_name}_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--model", choices=["stgnn", "gru"], default="stgnn")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--output", default="results")
    a = ap.parse_args(); run(a.data_dir, a.model, a.epochs, batch=a.batch, seed=a.seed, out_dir=a.output)
