from hashlib import sha256

import numpy as np
import pandas as pd

from data import CONFIG
from service import Service, payloads


def assigned(user):
    bucket = int.from_bytes(sha256(user.encode()).digest()[:8], "big")
    return bucket < CONFIG["canary_share"] * 2**64


def action(count, failures, p95):
    if count < CONFIG["min_canary"]:
        return "hold"
    if failures / count > CONFIG["error_limit"]:
        return "rollback_errors"
    if p95 > CONFIG["latency_limit_ms"]:
        return "rollback_latency"
    return "continue"


def replay(orders, stable, candidate, store, reference):
    size = CONFIG["window_size"]
    stream = orders[orders.period == "replay"]
    first = stream.iloc[:2 * size]
    far = stream.iloc[2 * size:].query("distance_km >= 800").iloc[:size]
    rest = stream.loc[stream.predicted_at > far.predicted_at.max()].iloc[:2 * size]
    windows = [first.iloc[:size], first.iloc[size:], far, rest.iloc[:size], rest.iloc[size:]]
    if any(len(window) != size for window in windows):
        raise ValueError("Insufficient replay data")
    workers = {version.version: Service(version, store.copy()) for version in (stable, candidate)}
    active = "shadow"
    journal, decisions = [], []
    ref_far = float((reference.distance_km >= 800).mean())
    try:
        for i, window in enumerate(windows):
            state = active
            if i == 1:
                for service in workers.values():
                    for key in window.order_id.iloc[:100]:
                        event, arrival, _ = store[key]
                        service.store[key] = (event, arrival, -1)
            rows = []
            for row, payload in zip(window.itertuples(index=False), payloads(window)):
                version = candidate if active == "canary" and assigned(row.user_id) else stable
                failure = i == 3 and version is candidate and row.order_id % 4 == 0
                source = workers[version.version]
                result = None if failure else source.handle(payload)
                shadow = workers[candidate.version].handle(payload) if state == "shadow" else None
                rows.append({
                    "window": i, "order_id": row.order_id, "predicted_at": row.predicted_at,
                    "version": version.version, "data_version": version.data_version,
                    "feature_version": version.feature_version, "failure": failure,
                    "degraded": result["degraded"] if result else False,
                    "reason": result["reason"] if result else "injected_http_503",
                    "eta": result["eta_hours"] if result else np.nan,
                    "shadow_eta": shadow["eta_hours"] if shadow else np.nan,
                    "latency_ms": 40 if failure else 15 if version is stable else 8,
                })
            decisions.extend(rows)
            frame = pd.DataFrame(rows)
            canary = frame[frame.version == candidate.version]
            errors = int(canary.failure.sum())
            p95 = float(canary.latency_ms.quantile(0.95)) if len(canary) else None
            shift = float((window.distance_km >= 800).mean()) - ref_far
            invalid = int(frame.reason.eq("feature_invalid").sum())
            if state == "shadow":
                reason = "shadow_passed" if np.allclose(frame.eta, frame.shadow_eta, atol=1e-9) else "shadow_mismatch"
                if reason == "shadow_passed":
                    active = "canary"
            elif state == "canary":
                reason = action(len(canary), errors, p95)
                if reason.startswith("rollback"):
                    active = "stable"
                elif invalid:
                    reason = "hold_contract_repair"
                elif abs(shift) > CONFIG["shift_limit"]:
                    reason = "investigate_mix"
            else:
                reason = "stable_verified" if not frame.failure.any() and frame.version.eq(stable.version).all() else "recovery_failed"
            journal.append({"window": i, "start": window.predicted_at.min().isoformat(),
                            "end": window.predicted_at.max().isoformat(), "before": state, "after": active,
                            "reason": reason, "n": len(frame), "candidate_n": len(canary), "errors": errors,
                            "candidate_p95_ms": p95, "invalid": invalid, "missing": int(frame.reason.eq("feature_missing").sum()),
                            "far_share": ref_far + shift, "reference_far_share": ref_far,
                            "degraded": int(frame.degraded.sum()), "shadow_n": int(frame.shadow_eta.notna().sum())})
    finally:
        for service in workers.values():
            service.close()
    return pd.DataFrame(decisions), journal


def cohorts(decisions, labels, snapshot):
    joined = decisions.merge(labels, on="order_id", validate="one_to_one")
    joined["day"] = joined.predicted_at.dt.strftime("%Y-%m-%d")
    rows = []
    for (day, version), frame in joined.groupby(["day", "version"]):
        ready = ((frame.predicted_at + pd.Timedelta(hours=CONFIG["maturity_hours"]) <= snapshot)
                 & (frame.available_at <= snapshot))
        complete = ready.all()
        served = frame.eta.notna()
        rows.append({"day": day, "version": version, "n": len(frame),
                     "ready_share": float(ready.mean()), "served": int(served.sum()),
                     "mae": float((frame.hours - frame.eta).abs().mean()) if complete and served.any() else None})
    return pd.DataFrame(rows)
