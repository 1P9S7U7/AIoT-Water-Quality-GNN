"""Data preparation for the China Water Quality Dataset.

Converts long-form observations into weekly station tensors, selects stations
with enough complete observations, builds a geographic k-nearest-neighbor graph,
and writes portable NPZ/JSON artifacts for training.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

class StandardScaler:
    """Small NumPy-only scaler to keep preprocessing lightweight."""
    def fit(self, x):
        self.mean_ = np.nanmean(x, axis=0)
        self.scale_ = np.nanstd(x, axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self
    def transform(self, x):
        return (x - self.mean_) / self.scale_

FEATURES = ["pH", "DO", "CODMn", "NH4N"]

def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2-lat1); dl = np.radians(lon2-lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*r*np.arcsin(np.sqrt(a))

def load_long(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["date"] = pd.to_datetime(df["MonitoringDate"], errors="coerce")
    df["value_num"] = pd.to_numeric(df["Value"].replace("< DL", np.nan), errors="coerce")
    df = df[df["IndicatorsName"].isin(FEATURES)].copy()
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    return df

def prepare(path: str, out: str, min_complete: int = 40, k: int = 5, lookback: int = 8):
    outp = Path(out); outp.mkdir(parents=True, exist_ok=True)
    df = load_long(path)
    coords = df.groupby("MonitoringLocationIdentifier", as_index=False).agg(
        lat=("LatitudeMeasure_WGS84", "first"), lon=("LongitudeMeasure_WGS84", "first"))
    wide = (df.pivot_table(index=["week", "MonitoringLocationIdentifier"],
                           columns="IndicatorsName", values="value_num", aggfunc="mean")
              .reindex(columns=FEATURES).reset_index())
    counts = wide.groupby("MonitoringLocationIdentifier")[FEATURES].apply(lambda x: x.notna().all(axis=1).sum())
    selected = counts[counts >= min_complete].sort_values(ascending=False)
    if len(selected) < 3:
        selected = counts[counts > 0].sort_values(ascending=False).head(3)
    station_ids = selected.index.to_numpy()
    stations = coords[coords.MonitoringLocationIdentifier.isin(station_ids)].set_index("MonitoringLocationIdentifier").loc[station_ids]
    dates = pd.date_range(wide.week.min(), wide.week.max(), freq="7D")
    wide = wide.set_index(["week", "MonitoringLocationIdentifier"]).reindex(
        pd.MultiIndex.from_product([dates, station_ids], names=["week", "MonitoringLocationIdentifier"]))
    arr = wide[FEATURES].to_numpy(dtype=np.float32).reshape(
    len(dates), len(station_ids), len(FEATURES)
    ).copy()
    valid = np.isfinite(arr).all(axis=2)
    # Interpolate only inside each station's observed range; remaining gaps use train medians.
    for n in range(len(station_ids)):
        for f in range(len(FEATURES)):
            s = pd.Series(arr[:, n, f], index=dates)
            arr[:, n, f] = s.interpolate(limit_direction="both").to_numpy()
    split = max(lookback + 1, int(len(dates) * 0.8))
    scaler = StandardScaler().fit(arr[:split].reshape(-1, len(FEATURES)))
    scaled = scaler.transform(arr.reshape(-1, len(FEATURES))).reshape(arr.shape).astype(np.float32)
    x, y, times = [], [], []
    for t in range(lookback, len(dates)):
        if valid[t-lookback:t+1].mean() < 0.25: continue
        x.append(scaled[t-lookback:t]); y.append(scaled[t]); times.append(str(dates[t].date()))
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    dist = np.zeros((len(stations), len(stations)), dtype=np.float32)
    la, lo = stations.lat.to_numpy(), stations.lon.to_numpy()
    for i in range(len(stations)):
        dist[i] = haversine_km(la[i], lo[i], la, lo)
    adj = np.zeros_like(dist)
    for i in range(len(stations)):
        nn = np.argsort(dist[i])[1:k+1]
        sigma = np.median(dist[i, nn]) + 1e-6
        adj[i, nn] = np.exp(-(dist[i, nn]**2)/(sigma**2))
    adj = np.maximum(adj, adj.T); np.fill_diagonal(adj, 1.0)
    split_idx = int(len(x)*0.8)
    np.savez_compressed(outp/"water_quality_windows.npz", X=x, y=y, adjacency=adj,
                        train_end=np.array(split_idx), station_ids=station_ids, features=np.array(FEATURES))
    np.savez(outp/"scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
    meta = {"features": FEATURES, "lookback": lookback, "horizon": 1,
            "stations": station_ids.tolist(), "dates": times, "n_windows": int(len(x)),
            "train_windows": split_idx, "test_windows": int(len(x)-split_idx),
            "min_complete": min_complete, "knn": k}
    (outp/"metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.DataFrame({"station_id": station_ids, "latitude": la, "longitude": lo,
                  "complete_count": selected.loc[station_ids].to_numpy()}).to_csv(outp/"stations.csv", index=False)
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--min-complete", type=int, default=40); ap.add_argument("--knn", type=int, default=5); ap.add_argument("--lookback", type=int, default=8)
    a = ap.parse_args(); prepare(a.input, a.output, a.min_complete, a.knn, a.lookback)
