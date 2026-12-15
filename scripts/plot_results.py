"""Generate report figures from JSON files in results/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FEATURES = ["pH", "DO", "CODMn", "NH4N"]


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def plot_eda_correlation(report_stats: dict, out_dir: Path) -> Path:
    corr = np.asarray(report_stats["correlation_matrix"], dtype=float)
    features = report_stats["data"]["features"]

    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=200)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Hệ số tương quan Pearson (r)")

    ax.set_xticks(range(len(features)), features)
    ax.set_yticks(range(len(features)), features)
    ax.set_title("Ma trận tương quan giữa 4 chỉ số chất lượng nước")

    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            color = "white" if abs(corr[i, j]) > 0.55 else "black"
            ax.text(j, i, f"{corr[i, j]:.3f}", ha="center", va="center", color=color)

    fig.tight_layout()
    out_path = out_dir / "eda_correlation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_model_comparison(
    report_stats: dict,
    multi_seed: dict,
    fedavg_3c_rows: list[dict],
    out_dir: Path,
) -> Path:
    pers = report_stats["persistence_baseline"]
    gru = multi_seed["summary"]["gru"]
    stgnn = multi_seed["summary"]["stgnn"]
    abl5 = multi_seed["ablation_clients5"]

    gru_records = [r for r in multi_seed["records"] if r["model"] == "gru"]
    stg_records = [r for r in multi_seed["records"] if r["model"] == "stgnn"]

    gru_rmse_vals = [r["rmse_scaled"] for r in gru_records]
    stg_rmse_vals = [r["rmse_scaled"] for r in stg_records]
    fa3_r2_vals = [r["r2_scaled"] for r in fedavg_3c_rows]
    fa3_rmse_vals = [r["rmse_scaled"] for r in fedavg_3c_rows]

    labels = [
        "Persistence\nBaseline",
        "GRU\n(3 seeds)",
        "ST-GNN\n(3 seeds)",
        "FedAvg 3C\n(3 seeds)",
        "FedAvg 5C\n(seed 42)",
    ]
    r2_means = [
        pers["r2_scaled"],
        gru["r2_scaled_mean"],
        stgnn["r2_scaled_mean"],
        float(np.mean(fa3_r2_vals)),
        abl5["r2_scaled"],
    ]
    r2_stds = [
        0.0,
        gru["r2_scaled_std"],
        stgnn["r2_scaled_std"],
        float(np.std(fa3_r2_vals, ddof=1)),
        0.0,
    ]
    rmse_means = [
        pers["rmse_scaled"],
        float(np.mean(gru_rmse_vals)),
        float(np.mean(stg_rmse_vals)),
        float(np.mean(fa3_rmse_vals)),
        abl5["rmse_scaled"],
    ]
    rmse_stds = [
        0.0,
        float(np.std(gru_rmse_vals, ddof=1)),
        float(np.std(stg_rmse_vals, ddof=1)),
        float(np.std(fa3_rmse_vals, ddof=1)),
        0.0,
    ]
    colors = ["#8d99ae", "#457b9d", "#f77f00", "#1d84b5", "#43aa8b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=200)
    x = np.arange(len(labels))

    bars1 = ax1.bar(x, r2_means, yerr=r2_stds, capsize=4, color=colors, edgecolor="#222222", width=0.58)
    ax1.set_ylim(0.765, 0.802)
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("R² (scaled)")
    ax1.set_title("So sánh R² chuẩn hóa (cao hơn là tốt hơn)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val, std in zip(bars1, r2_means, r2_stds):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + std + 0.0012, f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(x, rmse_means, yerr=rmse_stds, capsize=4, color=colors, edgecolor="#222222", width=0.58)
    ax2.set_ylim(0.78, 0.835)
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("RMSE (scaled)")
    ax2.set_title("So sánh RMSE chuẩn hóa (thấp hơn là tốt hơn)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val, std in zip(bars2, rmse_means, rmse_stds):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + std + 0.0015, f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path = out_dir / "model_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_per_feature_r2(multi_seed: dict, fedavg_3c_rows: list[dict], out_dir: Path) -> Path:
    gru_r2 = multi_seed["summary"]["gru"]["r2_per_feature_scaled_mean"]
    stg_r2 = multi_seed["summary"]["stgnn"]["r2_per_feature_scaled_mean"]
    fa3_r2 = np.mean([r["r2_per_feature_scaled"] for r in fedavg_3c_rows], axis=0).tolist()

    x = np.arange(len(FEATURES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=200)
    b1 = ax.bar(x - width, gru_r2, width, label="GRU Baseline (3 seeds)", color="#457b9d", edgecolor="#222222")
    b2 = ax.bar(x, stg_r2, width, label="ST-GNN Residual (3 seeds)", color="#f77f00", edgecolor="#222222")
    b3 = ax.bar(x + width, fa3_r2, width, label="FedAvg ST-GNN 3C (3 seeds)", color="#1d84b5", edgecolor="#222222")

    ax.set_ylim(0.70, 0.88)
    ax.set_xticks(x, FEATURES)
    ax.set_ylabel("R² theo từng chỉ số (scaled)")
    ax.set_title("So sánh R² trung bình 3 seed theo từng chỉ số chất lượng nước")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "per_feature_r2.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fedavg_loss(histories: dict[int, list[dict]], out_dir: Path) -> Path:
    rounds = [row["round"] for row in histories[42]]
    curves = {seed: [row["mean_local_loss"] for row in rows] for seed, rows in histories.items()}
    mean_curve = np.mean(list(curves.values()), axis=0)

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=200)
    styles = {
        42: ("Seed 42", "--", "#3a86ff"),
        43: ("Seed 43", "-.", "#ffbe0b"),
        44: ("Seed 44", ":", "#06d6a0"),
    }
    for seed, (label, ls, color) in styles.items():
        ax.plot(rounds, curves[seed], linestyle=ls, color=color, linewidth=1.8, label=label)
    ax.plot(rounds, mean_curve, marker="o", color="#1d3557", linewidth=2.4, label="Trung bình 3 seed")

    ax.set_xticks(rounds)
    ax.set_xlabel("Vòng truyền thông FedAvg (Round)")
    ax.set_ylabel("Mean Local Masked MSE Loss")
    ax.set_title("Quá trình hội tụ hàm mất mát cục bộ của FedAvg (3 clients, 20 rounds)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    fig.tight_layout()
    out_path = out_dir / "fedavg_loss_3seeds.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main(results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_stats = _load_json(results_dir / "report_stats.json")
    multi_seed = _load_json(results_dir / "multi_seed_summary.json")
    fedavg_3c_rows = [
        _load_json(results_dir / "fedavg_metrics.json"),
        _load_json(results_dir / "seed_43" / "fedavg_metrics.json"),
        _load_json(results_dir / "seed_44" / "fedavg_metrics.json"),
    ]
    histories = {
        42: _load_json(results_dir / "fedavg_history.json"),
        43: _load_json(results_dir / "seed_43" / "fedavg_history.json"),
        44: _load_json(results_dir / "seed_44" / "fedavg_history.json"),
    }

    generated = [
        plot_eda_correlation(report_stats, out_dir),
        plot_model_comparison(report_stats, multi_seed, fedavg_3c_rows, out_dir),
        plot_per_feature_r2(multi_seed, fedavg_3c_rows, out_dir),
        plot_fedavg_loss(histories, out_dir),
    ]
    for path in generated:
        print(f"Saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--output-dir", type=Path, default=RESULTS / "figures")
    args = ap.parse_args()
    main(args.results_dir, args.output_dir)
