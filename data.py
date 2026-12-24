import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
FEATURES = ["distance_km", "load", "weather"]


def generate():
    cfg = CONFIG
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["orders_per_period"]
    start = pd.Timestamp(cfg["first_day"])
    days = pd.Timedelta(days=cfg["period_days"])
    orders, events, labels = [], [], []
    for number, period in enumerate(cfg["periods"]):
        origin = start + number * days
        times = origin + pd.to_timedelta(np.arange(n) * days.total_seconds() / n, unit="s")
        ids = np.arange(number * n, (number + 1) * n)
        distance = rng.uniform(*cfg["distance_km"], n)
        load = rng.uniform(*cfg["load"], n)
        rain = rng.random(n) < cfg["rain_probability"]
        weather = np.where(rain, "rain", "dry")
        hours = np.clip(12 + 0.04 * distance + 18 * load + 6 * rain
                        + rng.normal(0, cfg["noise_std_hours"], n), 1, 168)
        delay = np.where(rng.random(n) < cfg["late_probability"], 120, 10)
        event_time = times - pd.Timedelta(seconds=60)
        arrivals = event_time + pd.to_timedelta(delay, unit="s")
        orders.append(pd.DataFrame({
            "period": period, "order_id": ids, "user_id": [f"u{i}" for i in ids],
            "predicted_at": times, "distance_km": distance, "weather": weather,
        }))
        events.append(pd.DataFrame({"order_id": ids, "event_at": event_time,
                                    "arrived_at": arrivals, "load": load}))
        completed = times + pd.to_timedelta(hours, unit="h")
        labels.append(pd.DataFrame({"order_id": ids, "hours": hours, "completed_at": completed,
                                    "available_at": completed + pd.Timedelta(hours=1)}))
    return tuple(pd.concat(parts, ignore_index=True) for parts in (orders, events, labels))


def point_in_time(orders, events):
    joined = orders.merge(events, on="order_id", how="left", validate="one_to_one")
    visible = (joined.event_at <= joined.predicted_at) & (joined.arrived_at <= joined.predicted_at)
    return joined.assign(load=joined.load.where(visible))


def mature(frame, labels, cutoff):
    ready = frame.predicted_at + pd.Timedelta(hours=CONFIG["maturity_hours"]) <= cutoff
    current = frame.loc[ready].merge(labels, on="order_id", validate="one_to_one")
    if len(current) != ready.sum() or (current.available_at > cutoff).any():
        raise ValueError("Incomplete labels")
    return current


def split(orders, events, labels):
    rows = point_in_time(orders, events)
    result, summary = {}, []
    for name, part in rows.groupby("period", sort=False):
        start = part.predicted_at.min()
        cutoff = start + pd.Timedelta(days=CONFIG["period_days"])
        result[name] = mature(part, labels, cutoff)
        summary.append({"period": name, "start": start.isoformat(), "end_exclusive": cutoff.isoformat(),
                        "rows": len(part), "ready": len(result[name]), "excluded": len(part) - len(result[name]),
                        "missing_feature": int(part.load.isna().sum())})
    return result, summary
