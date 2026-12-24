from datetime import timedelta
import unittest

import numpy as np
import pandas as pd

from data import generate, point_in_time, split
from models import compile_linear, fit, predict
from rollout import action, assigned, replay
from service import Bundle, Service, payloads, store_from


class DeliveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders, cls.events, cls.labels = generate()
        cls.splits, _ = split(cls.orders, cls.events, cls.labels)
        cls.model = fit(cls.splits["train"], "linear")
        cls.base = Bundle("v1", "train", "pit-1", cls.model, 5, False)
        cls.fast = Bundle("v2", "train", "pit-2", compile_linear(cls.model), 5, True)
        cls.store = store_from(cls.events)

    def test_time_boundaries(self):
        orders = self.orders.iloc[:1]
        at = orders.predicted_at.iloc[0]
        row = self.events.iloc[:1].copy()
        row["event_at"] = at
        row["arrived_at"] = at
        self.assertEqual(point_in_time(orders, row).load.iloc[0], row.load.iloc[0])
        for field in ("arrived_at", "event_at"):
            future = row.copy()
            future[field] = at + timedelta(seconds=1)
            a = point_in_time(orders, future)
            future["load"] = 999
            b = point_in_time(orders, future)
            self.assertTrue(a.load.isna().all())
            np.testing.assert_array_equal(predict(self.model, a), predict(self.model, b))

    def test_online_parity_and_request_validation(self):
        rows = self.splits["test"].iloc[:100]
        service = Service(self.fast, self.store)
        self.addCleanup(service.close)
        inputs = payloads(rows)
        expected = predict(self.model, rows)
        np.testing.assert_allclose([service.handle(x)["eta_hours"] for x in inputs], expected, atol=1e-10)
        reordered = dict(reversed(list(inputs[0].items())))
        self.assertEqual(service.handle(reordered)["eta_hours"], service.handle(inputs[0])["eta_hours"])
        self.assertTrue(service.handle({**inputs[0], "weather": "fog"})["degraded"])
        for invalid in ({k: v for k, v in inputs[0].items() if k != "weather"},
                        {**inputs[0], "distance_km": -1}, {**inputs[0], "distance_km": np.nan}):
            with self.assertRaises(ValueError):
                service.handle(invalid)

    def test_timeout(self):
        service = Service(self.fast, self.store, delay=0.1)
        self.addCleanup(service.close)
        result = service.handle(payloads(self.orders.iloc[:1])[0])
        self.assertEqual(result["reason"], "feature_timeout")
        self.assertTrue(result["degraded"])
        self.assertTrue(1 <= result["eta_hours"] <= 168)

    def test_rollback(self):
        self.assertEqual(action(59, 0, 10), "hold")
        self.assertEqual(action(100, 1, 100), "continue")
        self.assertEqual(action(100, 2, 10), "rollback_errors")
        self.assertEqual(action(100, 0, 101), "rollback_latency")
        self.assertEqual(assigned("u17"), assigned("u17"))
        rows, log = replay(self.orders, self.base, self.fast, self.store, self.splits["train"])
        self.assertEqual([event["reason"] for event in log],
                         ["shadow_passed", "hold_contract_repair", "investigate_mix", "rollback_errors", "stable_verified"])
        after = rows[rows.window == 4]
        self.assertTrue(after.version.eq("v1").all() and after.feature_version.eq("pit-1").all())
        self.assertTrue(after.data_version.eq("train").all())
        self.assertFalse(after.failure.any())
        expected = predict(self.model, self.splits["replay"].set_index("order_id").loc[after.order_id])
        np.testing.assert_allclose(expected, after.eta, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
