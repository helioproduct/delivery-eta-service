from hashlib import sha256
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmark import measure
from data import CONFIG, generate, split
from models import calibrate, compile_linear, evaluate, fit, interval_for_gain, metrics, predict
from rollout import cohorts, replay
from service import Bundle, payloads, store_from

REPORTS = Path("reports")
ARTIFACTS = Path("artifacts")


def write(name, content):
    (REPORTS / name).write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    REPORTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    orders, events, labels = generate()
    splits, periods = split(orders, events, labels)
    hashes = {key: sha256(frame.to_csv(index=False).encode()).hexdigest()
              for key, frame in zip(("orders", "events", "labels"), (orders, events, labels))}
    files = sorted(Path(".").glob("*.py")) + [Path("config.json"), Path("requirements.txt")]
    code = {path.name: sha256(path.read_bytes()).hexdigest() for path in files}
    write("manifest.json", {"code": code, "data": hashes, "periods": periods,
                            "python": platform.python_version(), "machine": platform.machine(),
                            "seed": CONFIG["seed"]})
    train, valid = splits["train"], splits["valid"]
    models = {kind: fit(train, kind) for kind in ("median", "linear", "boost")}
    validation = {kind: metrics(valid.hours, predict(model, valid)) for kind, model in models.items()}
    best = min(value["mae"] for value in validation.values())
    chosen = next(name for name in models if validation[name]["mae"] <= best + CONFIG["selection_tolerance_hours"])
    write("selection.json", {"validation": validation, "chosen": chosen})
    if chosen != "linear":
        raise ValueError("This serving optimization requires the linear candidate")
    base, model = models["median"], models[chosen]
    radius = calibrate(model, splits["calibration"])
    test = splits["test"]
    results = {"median": evaluate(test, base, calibrate(base, splits["calibration"])),
               "linear": evaluate(test, model, radius), "paired": interval_for_gain(test, base, model)}
    write("offline.json", results)
    print("Offline", results["linear"]["all"], flush=True)

    store = store_from(events)
    joblib.dump(store, ARTIFACTS / "store.joblib")
    bundles = [Bundle("v1", "train", "pit-1", model, radius, False),
               Bundle("v2", "train", "pit-2", compile_linear(model), radius, True)]
    inputs = payloads(test)
    summary, measurements = {}, []
    for bundle in bundles:
        path = ARTIFACTS / (bundle.version + ".joblib")
        joblib.dump(bundle, path)
        summary[bundle.version], times = measure(bundle, store, inputs, path)
        measurements.append(times)
    fast = np.array([bundles[1].forecast(row.distance_km, None if pd.isna(row.load) else row.load, row.weather)
                     for row in test.itertuples(index=False)])
    summary["max_eta_difference"] = float(np.abs(fast - predict(model, test)).max())
    summary["optimized_quality"] = metrics(test.hours, fast, radius)
    if summary["max_eta_difference"] > 1e-9 or summary["v2"]["latency_ms"][1] > CONFIG["latency_limit_ms"]:
        raise ValueError("Candidate fails parity or latency")
    write("benchmark.json", summary)
    pd.concat(measurements).to_csv(REPORTS / "timings.csv", index=False)
    print("Benchmark", summary, flush=True)

    decisions, journal = replay(orders, *bundles, store, train)
    decisions.to_csv(REPORTS / "decisions.csv", index=False)
    write("rollout.json", journal)
    for name, snapshot in [("early", decisions.predicted_at.max()), ("mature", decisions.predicted_at.max() + pd.Timedelta(days=8))]:
        cohorts(decisions, labels, snapshot).to_csv(REPORTS / f"cohorts-{name}.csv", index=False)
    if journal[-2]["after"] != "stable" or journal[-1]["reason"] != "stable_verified":
        raise ValueError("Rollback failed")
    print("Rollout", [row["reason"] for row in journal], flush=True)

    fresh = fit(splits["replay"], "linear")
    new_bundle = Bundle("v3", "replay", "pit-2", compile_linear(fresh),
                        calibrate(fresh, splits["update_calibration"]), True)
    update = splits["update_validation"]
    old_quality = evaluate(update, model, radius)
    new_quality = evaluate(update, fresh, new_bundle.radius)
    path = ARTIFACTS / "v3.joblib"
    joblib.dump(new_bundle, path)
    timing, raw = measure(new_bundle, store, payloads(update), path)
    raw.to_csv(REPORTS / "update-timings.csv", index=False)
    passes = (all(new_quality[key]["mae"] <= old_quality[key]["mae"] + CONFIG["selection_tolerance_hours"]
                  for key in ("all", "near", "far", "rain"))
              and new_quality["all"]["coverage"] >= CONFIG["minimum_coverage"]
              and timing["latency_ms"][1] <= CONFIG["latency_limit_ms"])
    write("update.json", {"current": old_quality, "candidate": new_quality, "benchmark": timing,
                          "eligible": passes, "active": "v1", "next": "shadow" if passes else "keep_v1"})
    print("Update", passes, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
