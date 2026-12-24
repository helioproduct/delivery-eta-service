from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

import joblib
import pandas as pd

from data import FEATURES
from models import predict


@dataclass(frozen=True)
class Bundle:
    version: str
    data_version: str
    feature_version: str
    model: object
    radius: float
    optimized: bool

    def forecast(self, distance, load, weather):
        if self.optimized:
            values = self.model
            actual = values["fill"][1] if load is None else load
            estimate = (values["intercept"] + distance * values["weights"][0]
                        + actual * values["weights"][1] + values["weather"].get(weather, 0))
            return min(168, max(1, estimate))
        frame = pd.DataFrame([[distance, load, weather]], columns=FEATURES)
        return float(predict(self.model, frame)[0])


def parse(payload):
    if not isinstance(payload, dict) or set(payload) != {"order_id", "predicted_at", "distance_km", "weather"}:
        raise ValueError("Invalid fields")
    key, distance, weather = payload["order_id"], payload["distance_km"], payload["weather"]
    if type(key) is not int or key < 0 or type(distance) not in (int, float) or not 0 <= distance <= 1000:
        raise ValueError("Invalid order or distance")
    if not isinstance(weather, str) or not weather.strip() or len(weather) > 32:
        raise ValueError("Invalid weather")
    instant = datetime.fromisoformat(payload["predicted_at"])
    if instant.tzinfo is None:
        raise ValueError("Timezone required")
    return key, instant.astimezone(timezone.utc), distance, weather


def store_from(events):
    return {row.order_id: (row.event_at.to_pydatetime(), row.arrived_at.to_pydatetime(), row.load)
            for row in events.itertuples(index=False)}


def payloads(orders):
    return [{"order_id": row.order_id, "predicted_at": row.predicted_at.isoformat(),
             "distance_km": row.distance_km, "weather": row.weather}
            for row in orders.itertuples(index=False)]


class Service:
    def __init__(self, bundle, store, delay=0):
        self.bundle, self.store, self.delay = bundle, store, delay
        self.pool = ThreadPoolExecutor(max_workers=2)

    def close(self):
        self.pool.shutdown(cancel_futures=True)

    def lookup(self, key, instant):
        if self.delay:
            sleep(self.delay)
        item = self.store.get(key)
        if item is None or item[0] > instant or item[1] > instant:
            return None, "feature_missing"
        value = item[2]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            return None, "feature_invalid"
        return value, None

    def handle(self, payload):
        key, instant, distance, weather = parse(payload)
        started = perf_counter()
        pending = self.pool.submit(self.lookup, key, instant)
        try:
            load, reason = pending.result(timeout=0.02)
        except TimeoutError:
            pending.cancel()
            load, reason = None, "feature_timeout"
        lookup_ms = (perf_counter() - started) * 1000
        if weather not in ("dry", "rain") and reason is None:
            reason = "unknown_weather"
        bundle = self.bundle
        start_model = perf_counter()
        eta = bundle.forecast(distance, load, weather)
        elapsed = (perf_counter() - start_model) * 1000
        return {"request_id": str(uuid4()), "version": bundle.version, "data_version": bundle.data_version,
                "feature_version": bundle.feature_version, "eta_hours": eta, "lower_hours": max(1, eta - bundle.radius),
                "upper_hours": min(168, eta + bundle.radius), "degraded": reason is not None, "reason": reason,
                "lookup_ms": lookup_ms, "model_ms": elapsed}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 4096:
                raise ValueError("Invalid size")
            payload = json.loads(self.rfile.read(size))
            result = self.server.service.handle(payload)
            status = 200
        except (ValueError, TypeError, OverflowError):
            result, status = {"error": "invalid_request"}, 422
        content = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def server(service, port=0):
    http = HTTPServer(("127.0.0.1", port), Handler)
    http.service = service
    return http


if __name__ == "__main__":
    folder = Path("artifacts")
    service = Service(joblib.load(folder / "v1.joblib"), joblib.load(folder / "store.joblib"))
    try:
        with server(service, 8080) as http:
            http.serve_forever()
    finally:
        service.close()
