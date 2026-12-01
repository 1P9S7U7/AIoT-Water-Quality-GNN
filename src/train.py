"""Train a local model on prepared windows and report MAE/RMSE/R2."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .models import STGNN, GRUBaseline

def run(data_dir, model_name="stgnn", epochs=20, lr=1e-3, batch=32, out_dir="results"):
    d=np.load(Path(data_dir)/"water_quality_windows.npz", allow_pickle=True)
    X=torch.tensor(d["X"], dtype=torch.float32); y=torch.tensor(d["y"], dtype=torch.float32); adj=torch.tensor(d["adjacency"], dtype=torch.float32)
    end=int(d["train_end"]); trainX,trainy=X[:end],y[:end]; testX,testy=X[end:],y[end:]
    model=STGNN(X.shape[-1]) if model_name=="stgnn" else GRUBaseline(X.shape[-1]); opt=torch.optim.Adam(model.parameters(), lr=lr); loss_fn=torch.nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        order=torch.randperm(len(trainX)); total=0
        for ix in order.split(batch):
            pred=model(trainX[ix],adj); loss=loss_fn(pred,trainy[ix]); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(ix)
        if (epoch+1)%max(1,epochs//5)==0: print(f"epoch={epoch+1} train_mse={total/len(trainX):.6f}")
    model.eval()
    with torch.no_grad(): pred=model(testX,adj).numpy(); true=testy.numpy()
    mae=float(mean_absolute_error(true.reshape(-1,true.shape[-1]),pred.reshape(-1,pred.shape[-1])))
    rmse=float(np.sqrt(mean_squared_error(true.reshape(-1,true.shape[-1]),pred.reshape(-1,pred.shape[-1]))))
    r2=float(r2_score(true.reshape(-1,true.shape[-1]),pred.reshape(-1,pred.shape[-1]), multioutput="variance_weighted"))
    result={"model":model_name,"epochs":epochs,"test_mae_scaled":mae,"test_rmse_scaled":rmse,"test_r2_scaled":r2,"n_train":len(trainX),"n_test":len(testX)}
    Path(out_dir).mkdir(exist_ok=True); torch.save(model.state_dict(),Path(out_dir)/(model_name+".pt")); (Path(out_dir)/(model_name+"_metrics.json")).write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); return result
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",required=True); ap.add_argument("--model",choices=["stgnn","gru"],default="stgnn"); ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--output",default="results"); a=ap.parse_args(); run(a.data_dir,a.model,a.epochs,out_dir=a.output)
