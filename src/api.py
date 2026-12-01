"""FastAPI demo for the AIoT water quality project."""

from pathlib import Path
import csv
import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

app = FastAPI(
    title="AIoT Water Quality Prediction",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def read_json(path: Path):
    if not path.exists():
        return {"status": "not_run"}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def root():
    return {
        "project": "AIoT Water Quality Prediction",
        "stage": "Giai đoạn 1",
        "model": "ST-GNN + FedAvg",
        "student": "Nguyễn Ngọc Phú",
        "supervisor": "Nguyễn Quang Hùng",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "data_ready": (
            DATA_DIR / "water_quality_windows.npz"
        ).exists(),
    }


@app.get("/metadata")
def metadata():
    return read_json(DATA_DIR / "metadata.json")


@app.get("/stations")
def stations():
    path = DATA_DIR / "stations.csv"

    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@app.get("/metrics/{model_name}")
def metrics(model_name: str):
    return read_json(RESULTS_DIR / f"{model_name}_metrics.json")


@app.get("/federated")
def federated():
    return read_json(RESULTS_DIR / "fedavg_history.json")


DASHBOARD_DIR = ROOT / "dashboard"
if DASHBOARD_DIR.exists():
    app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
