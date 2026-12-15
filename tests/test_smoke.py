"""Smoke tests for preprocessing, models, federated aggregation, and API."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from src.data_pipeline import StandardScaler, _fill_train_then_forward, haversine_km

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


class TestDataPipeline(unittest.TestCase):
    def test_haversine_symmetry_and_zero(self):
        self.assertAlmostEqual(haversine_km(10.0, 106.0, 10.0, 106.0), 0.0, places=6)
        d1 = haversine_km(10.77, 106.69, 21.02, 105.85)
        d2 = haversine_km(21.02, 105.85, 10.77, 106.69)
        self.assertAlmostEqual(d1, d2, places=6)
        self.assertGreater(d1, 1000.0)

    def test_leakage_safe_fill_does_not_use_future_test_values(self):
        # Shape: (T=6, N=1, F=1), split_date=4
        arr = np.array([[[1.0]], [[np.nan]], [[3.0]], [[4.0]], [[np.nan]], [[999.0]]], dtype=np.float32)
        observed = np.isfinite(arr)
        filled = _fill_train_then_forward(arr, observed, split_date=4)
        # Train gap at t=1 is interpolated linearly between 1.0 and 3.0 -> 2.0
        self.assertAlmostEqual(float(filled[1, 0, 0]), 2.0, places=5)
        # Leading test gap at t=4 must forward-fill from final train value (4.0), NOT look ahead to 999.0
        self.assertAlmostEqual(float(filled[4, 0, 0]), 4.0, places=5)

    def test_standard_scaler(self):
        x = np.array([[1.0, 10.0], [3.0, 10.0]], dtype=np.float32)
        scaler = StandardScaler().fit(x)
        z = scaler.transform(x)
        np.testing.assert_allclose(z[:, 0], [-1.0, 1.0], atol=1e-6)
        # Constant feature scale is clamped to 1.0 so output stays finite (0.0)
        np.testing.assert_allclose(z[:, 1], [0.0, 0.0], atol=1e-6)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in the active environment")
class TestModelsAndFedAvg(unittest.TestCase):
    def test_model_shapes_and_parameter_counts(self):
        import torch
        from src.models import GRUBaseline, STGNN

        stgnn = STGNN(features=4, hidden=32, horizon=1)
        gru = GRUBaseline(features=4, hidden=32)
        self.assertEqual(sum(p.numel() for p in stgnn.parameters()), 7012)
        self.assertEqual(sum(p.numel() for p in gru.parameters()), 3780)

        x = torch.randn(2, 8, 5, 4)
        adj = torch.eye(5)
        self.assertEqual(tuple(stgnn(x, adj).shape), (2, 5, 4))
        self.assertEqual(tuple(gru(x, adj).shape), (2, 5, 4))

    def test_fedavg_weighted_average(self):
        import torch
        from src.federated import fedavg

        s1 = {"w": torch.tensor([1.0, 3.0])}
        s2 = {"w": torch.tensor([5.0, 7.0])}
        avg = fedavg([s1, s2], [1, 3])
        torch.testing.assert_close(avg["w"], torch.tensor([4.0, 6.0]))


@unittest.skipUnless(HAS_FASTAPI, "FastAPI is not installed in the active environment")
class TestAPI(unittest.TestCase):
    def test_endpoints_return_200(self):
        from fastapi.testclient import TestClient
        from src.api import app

        client = TestClient(app)
        for path in ("/", "/health", "/metadata", "/stations", "/metrics/stgnn", "/federated"):
            resp = client.get(path)
            self.assertEqual(resp.status_code, 200, msg=f"Failed on {path}")


if __name__ == "__main__":
    unittest.main()
