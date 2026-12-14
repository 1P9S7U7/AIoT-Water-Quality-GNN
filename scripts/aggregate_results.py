"""Aggregate per-seed metrics and FedAvg ablation outputs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
models = ["gru", "stgnn", "fedavg_stgnn"]
records = []
for seed in [42, 43, 44]:
    folder = RESULTS if seed == 42 else RESULTS / f"seed_{seed}"
    for model in models:
        path = folder / f"{model}_metrics.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8")); row["seed"] = seed; records.append(row)
summary = {}
for model in models:
    rows = [r for r in records if r["model"] == model]
    if not rows: continue
    summary[model] = {"n_seeds": len(rows), "r2_scaled_mean": float(np.mean([r["r2_scaled"] for r in rows])), "r2_scaled_std": float(np.std([r["r2_scaled"] for r in rows], ddof=1)) if len(rows)>1 else 0.0, "mae_original_mean": float(np.mean([r["mae_original"] for r in rows])), "mae_original_std": float(np.std([r["mae_original"] for r in rows], ddof=1)) if len(rows)>1 else 0.0, "rmse_original_mean": float(np.mean([r["rmse_original"] for r in rows])), "rmse_original_std": float(np.std([r["rmse_original"] for r in rows], ddof=1)) if len(rows)>1 else 0.0, "r2_per_feature_scaled_mean": np.mean([r["r2_per_feature_scaled"] for r in rows], axis=0).tolist()}
abl_path = RESULTS / "ablation_clients5" / "fedavg_metrics.json"
out = {"records": records, "summary": summary, "ablation_clients5": json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else {"status":"not_run"}}
(RESULTS / "multi_seed_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
