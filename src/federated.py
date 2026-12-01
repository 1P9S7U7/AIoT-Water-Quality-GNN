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

def run(data_dir, rounds=5, clients=3, local_epochs=1, lr=1e-3, out_dir="results"):
    d=np.load(Path(data_dir)/"water_quality_windows.npz"); X=torch.tensor(d["X"],dtype=torch.float32); y=torch.tensor(d["y"],dtype=torch.float32); adj=torch.tensor(d["adjacency"],dtype=torch.float32)
    end=int(d["train_end"]); X,y=X[:end],y[:end]; shards=torch.tensor_split(torch.arange(len(X)),clients); global_model=STGNN(X.shape[-1]); history=[]
    for r in range(1,rounds+1):
        states=[]; weights=[]; losses=[]
        for ix in shards:
            local=copy.deepcopy(global_model); opt=torch.optim.Adam(local.parameters(),lr=lr); local.train()
            for _ in range(local_epochs):
                pred=local(X[ix],adj); loss=torch.nn.functional.mse_loss(pred,y[ix]); opt.zero_grad(); loss.backward(); opt.step()
            states.append(local.state_dict()); weights.append(len(ix)); losses.append(float(loss.detach()))
        global_model.load_state_dict(fedavg(states,weights)); row={"round":r,"clients":clients,"mean_local_loss":float(np.mean(losses))}; history.append(row); print(row)
    Path(out_dir).mkdir(exist_ok=True); torch.save(global_model.state_dict(),Path(out_dir)/"fedavg_stgnn.pt"); (Path(out_dir)/"fedavg_history.json").write_text(json.dumps(history,indent=2)); return history
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",required=True); ap.add_argument("--rounds",type=int,default=5); ap.add_argument("--clients",type=int,default=3); ap.add_argument("--local-epochs",type=int,default=1); ap.add_argument("--output",default="results"); a=ap.parse_args(); run(a.data_dir,a.rounds,a.clients,a.local_epochs,out_dir=a.output)
