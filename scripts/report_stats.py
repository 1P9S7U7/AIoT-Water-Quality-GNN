"""Generate EDA, persistence and model communication statistics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = ["pH", "DO", "CODMn", "NH4N"]

def masked_metrics(pred, true, mask, mean, scale):
    pred = np.asarray(pred); true = np.asarray(true); mask = np.asarray(mask, dtype=bool)
    err = pred - true; flat_err = err[mask]; flat_true = true[mask]
    pred_orig = pred * scale + mean; true_orig = true * scale + mean
    err_orig = pred_orig - true_orig; orig = err_orig[mask]
    return {
        "mae_scaled": float(np.mean(np.abs(flat_err))),
        "rmse_scaled": float(np.sqrt(np.mean(flat_err ** 2))),
        "r2_scaled": float(1 - np.sum(flat_err ** 2) / max(np.sum((flat_true - flat_true.mean()) ** 2), 1e-12)),
        "hae_scaled": float(np.max(np.abs(flat_err))),
        "mae_original": float(np.mean(np.abs(orig))),
        "rmse_original": float(np.sqrt(np.mean(orig ** 2))),
        "hae_original": float(np.max(np.abs(orig))),
    }


# Model parameter counts are derived from PyTorch when available.
try:
    import torch
    from src.models import GRUBaseline, STGNN
except ImportError:
    torch = None
    GRUBaseline = STGNN = None
d = np.load(DATA / "water_quality_windows.npz", allow_pickle=True)
scaler = np.load(DATA / "scaler.npz")
X, y = d["X"], d["y"]
y_mask = d["y_mask"].astype(bool)
end = int(d["train_end"])
mean, scale = scaler["mean"], scaler["scale"]

# Last observed input in each lookback window predicts the target week.
persistence_pred = X[end:, -1, :, :]
persistence = masked_metrics(persistence_pred, y[end:], y_mask[end:], mean, scale)

# Descriptive statistics are computed only over measured cells in original units.
y_orig = y * scale + mean
eda = {}
for i, feature in enumerate(FEATURES):
    values = y_orig[..., i][y_mask[..., i]]
    eda[feature] = {
        "observed_count": int(values.size),
        "missing_ratio": float(1.0 - y_mask[..., i].mean()),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "max": float(np.max(values)),
    }

valid_all = y_mask.all(axis=-1)
corr = np.corrcoef(y_orig[valid_all].T).tolist()
if STGNN is not None:
    stgnn = STGNN(len(FEATURES))
    gru = GRUBaseline(len(FEATURES))
    stgnn_params = sum(p.numel() for p in stgnn.parameters())
    gru_params = sum(p.numel() for p in gru.parameters())
else:
    stgnn_params = gru_params = None
payload_kb = None if stgnn_params is None else stgnn_params * 4 / 1024.0

out = {
    "data": {"n_windows": int(len(X)), "train_windows": end, "test_windows": int(len(X) - end), "stations": int(X.shape[2]), "features": FEATURES},
    "eda_original": eda,
    "correlation_matrix": corr,
    "persistence_baseline": persistence,
    "model_stats": {
        "stgnn_params": stgnn_params,
        "gru_params": gru_params,
        "stgnn_weight_kb_per_client_round": payload_kb,
        "total_fl_comm_mb_3clients_20rounds_up_down": None if payload_kb is None else float(payload_kb * 3 * 20 * 2 / 1024.0),
        "total_fl_comm_mb_5clients_20rounds_up_down": None if payload_kb is None else float(payload_kb * 5 * 20 * 2 / 1024.0),
    },
    "note": "Run this script with the project .venv activated so PyTorch model parameter and payload fields are populated.",
}
RESULTS.mkdir(exist_ok=True)
(RESULTS / "report_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
