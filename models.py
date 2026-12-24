import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CONFIG, FEATURES


def fit(train, kind):
    if kind == "median":
        return float(train.hours.median())
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), FEATURES[:2]),
        ("weather", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["weather"]),
    ])
    estimator = LinearRegression() if kind == "linear" else HistGradientBoostingRegressor(
        max_iter=80, max_leaf_nodes=15, random_state=CONFIG["seed"], early_stopping=False,
    )
    return make_pipeline(transform, estimator).fit(train[FEATURES], train.hours)


def predict(model, frame):
    if isinstance(model, float):
        return np.full(len(frame), model)
    return np.clip(model.predict(frame[FEATURES]), 1, 168)


def metrics(y, prediction, radius=None):
    error = np.asarray(y) - prediction
    result = {"n": len(error), "mae": float(np.abs(error).mean()),
              "underestimate_hours": float(np.maximum(error, 0).mean()),
              "late_count": int((error > 0).sum())}
    if radius is not None:
        lower, upper = np.maximum(1, prediction - radius), np.minimum(168, prediction + radius)
        result.update(coverage=float(((y >= lower) & (y <= upper)).mean()),
                      width=float((upper - lower).mean()))
    return result


def calibrate(model, frame):
    residuals = np.abs(frame.hours.to_numpy() - predict(model, frame))
    rank = int(np.ceil((len(residuals) + 1) * CONFIG["interval_coverage"]))
    return float(np.partition(residuals, rank - 1)[rank - 1])


def evaluate(frame, model, radius):
    predictions = predict(model, frame)
    masks = {"all": np.ones(len(frame), dtype=bool), "far": frame.distance_km >= CONFIG["slices"]["far_km"],
             "near": frame.distance_km < CONFIG["slices"]["near_km"], "rain": frame.weather == "rain",
             "late_feature": frame.load.isna()}
    return {name: metrics(frame.hours[mask].to_numpy(), predictions[mask], radius)
            for name, mask in masks.items()}


def interval_for_gain(frame, baseline, candidate):
    loss_a = np.abs(frame.hours.to_numpy() - predict(baseline, frame))
    loss_b = np.abs(frame.hours.to_numpy() - predict(candidate, frame))
    by_day = frame.assign(gain=loss_a - loss_b).groupby(frame.predicted_at.dt.floor("D")).gain.agg(["sum", "size"])
    rng = np.random.default_rng(CONFIG["seed"])
    picks = rng.integers(len(by_day), size=(CONFIG["bootstrap_repeats"], len(by_day)))
    draws = by_day["sum"].to_numpy()[picks].sum(axis=1) / by_day["size"].to_numpy()[picks].sum(axis=1)
    return {"gain_hours": float((loss_a - loss_b).mean()), "days": len(by_day),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def compile_linear(model):
    transform, estimator = model.steps[0][1], model.steps[1][1]
    numeric = transform.named_transformers_["numeric"]
    scaler = numeric.named_steps["standardscaler"]
    encoder = transform.named_transformers_["weather"]
    weights = estimator.coef_[:2] / scaler.scale_
    return {"intercept": float(estimator.intercept_ - weights @ scaler.mean_),
            "weights": weights.tolist(), "fill": numeric.named_steps["simpleimputer"].statistics_.tolist(),
            "weather": dict(zip(encoder.categories_[0], estimator.coef_[2:].tolist()))}
