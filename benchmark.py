from http.client import HTTPConnection
import json
from threading import Thread
from time import perf_counter, sleep
import tracemalloc

import joblib
import numpy as np
import pandas as pd

from data import CONFIG
from service import Service, server


def measure(bundle, store, inputs, path):
    service = Service(bundle, store)
    http = server(service)
    worker = Thread(target=http.serve_forever, kwargs={"poll_interval": 0.05})
    worker.start()
    samples = []
    size = path.stat().st_size
    count = CONFIG["requests_per_repeat"]
    rate = CONFIG["requests_per_second"]

    def request(payload):
        started = perf_counter()
        connection = HTTPConnection(*http.server_address, timeout=2)
        try:
            connection.request("POST", "/predict", json.dumps(payload), {"Content-Type": "application/json"})
            response = connection.getresponse()
            answer = json.loads(response.read())
            if response.status != 200:
                raise RuntimeError(answer)
        finally:
            connection.close()
        return {"latency_ms": (perf_counter() - started) * 1000, "model_ms": answer["model_ms"],
                "lookup_ms": answer["lookup_ms"], "order_id": payload["order_id"], "eta": answer["eta_hours"]}

    try:
        for item in inputs[:CONFIG["warmup"]]:
            request(item)
        for repeat in range(CONFIG["repeats"]):
            start = perf_counter()
            for i, item in enumerate(inputs[:count]):
                deadline = start + i / rate
                sleep(max(0, deadline - perf_counter()))
                sample = request(item)
                sample.update(version=bundle.version, repeat=repeat, schedule_lag_ms=(perf_counter() - deadline) * 1000
                              - sample["latency_ms"])
                samples.append(sample)
        tracemalloc.start()
        fresh = joblib.load(path)
        service.bundle = fresh
        for item in inputs[:20]:
            request(item)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    finally:
        http.shutdown()
        worker.join()
        http.server_close()
        service.close()
    df = pd.DataFrame(samples)
    summary = {"size_bytes": size, "python_peak_bytes": peak, "n": len(df),
               "max_schedule_lag_ms": float(df.schedule_lag_ms.max())}
    for key in ("latency_ms", "model_ms"):
        summary[key] = df[key].quantile([0.5, 0.95]).tolist()
    return summary, df
