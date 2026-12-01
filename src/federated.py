"""Small, dependency-light FedAvg simulation for the local ST-GNN model."""
from __future__ import annotations
import argparse, copy, json
from pathlib import Path
import numpy as np, torch
from .models import STGNN

def fedavg(states, weights):
    total=sum(weights); out={}
    for key in states[0]: out[key]=sum(s[key].float()*(w/total) for s,w in zip(states,weights))
    return out

def evaluate(model, X, y, adj):
    model.eval()

    with torch.no_grad():
        pred = model(X, adj).cpu().numpy()
        true = y.cpu().numpy()

    pred_flat = pred.reshape(-1, pred.shape[-1])
    true_flat = true.reshape(-1, true.shape[-1])

    err = pred_flat - true_flat

    mae_per_feature = np.mean(np.abs(err), axis=0)
    rmse_per_feature = np.sqrt(np.mean(err ** 2, axis=0))

    ss_res = np.sum(err ** 2, axis=0)
    ss_tot = np.sum(
        (true_flat - true_flat.mean(axis=0)) ** 2,
        axis=0,
    )

    ss_tot_safe = np.maximum(ss_tot, 1e-12)

    r2_per_feature = 1.0 - ss_res / ss_tot_safe

    # Global variance-weighted R2:
    # tính trực tiếp từ tổng SSE và tổng SST,
    # tránh lỗi broadcast/average theo từng feature.
    r2_weighted = float(
        1.0 - np.sum(ss_res) / np.sum(ss_tot_safe)
    )

    return {
        "model": "fedavg_stgnn",
        "mae_scaled": float(np.mean(mae_per_feature)),
        "rmse_scaled": float(
            np.sqrt(np.mean(err ** 2))
        ),
        "r2_scaled": r2_weighted,
        "features": [
            "pH",
            "DO",
            "CODMn",
            "NH4N",
        ],
        "mae_per_feature_scaled": (
            mae_per_feature.tolist()
        ),
        "rmse_per_feature_scaled": (
            rmse_per_feature.tolist()
        ),
        "r2_per_feature_scaled": (
            r2_per_feature.tolist()
        ),
        "n_test": int(len(X)),
    }

def run(data_dir, rounds=5, clients=3, local_epochs=1, lr=1e-3, out_dir="results"):
    d=np.load(Path(data_dir)/"water_quality_windows.npz"); X=torch.tensor(d["X"],dtype=torch.float32); y=torch.tensor(d["y"],dtype=torch.float32); adj=torch.tensor(d["adjacency"],dtype=torch.float32)
    end=int(d["train_end"]); train_x,train_y=X[:end],y[:end]; test_x,test_y=X[end:],y[end:]
    shards=torch.tensor_split(torch.arange(len(train_x)),clients); global_model=STGNN(X.shape[-1]); history=[]
    for r in range(1,rounds+1):
        states=[]; weights=[]; losses=[]
        for ix in shards:
            local=copy.deepcopy(global_model); opt=torch.optim.Adam(local.parameters(),lr=lr); local.train()
            for _ in range(local_epochs):
                pred=local(train_x[ix],adj); loss=torch.nn.functional.mse_loss(pred,train_y[ix]); opt.zero_grad(); loss.backward(); opt.step()
            states.append(local.state_dict()); weights.append(len(ix)); losses.append(float(loss.detach()))
        global_model.load_state_dict(fedavg(states,weights)); row={"round":r,"clients":clients,"mean_local_loss":float(np.mean(losses))}; history.append(row); print(row)
    Path(out_dir).mkdir(exist_ok=True); torch.save(global_model.state_dict(),Path(out_dir)/"fedavg_stgnn.pt"); (Path(out_dir)/"fedavg_history.json").write_text(json.dumps(history,indent=2));
    metrics=evaluate(global_model,test_x,test_y,adj); (Path(out_dir)/"fedavg_metrics.json").write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2)); return history, metrics
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",required=True); ap.add_argument("--rounds",type=int,default=5); ap.add_argument("--clients",type=int,default=3); ap.add_argument("--local-epochs",type=int,default=1); ap.add_argument("--output",default="results"); a=ap.parse_args(); run(a.data_dir,a.rounds,a.clients,a.local_epochs,out_dir=a.output)
