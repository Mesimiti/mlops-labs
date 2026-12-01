import json
import math
from pathlib import Path

PARAMS_PATH = Path(__file__).parent / "model_params.json"


def load_params() -> dict:
    with open(PARAMS_PATH, "r") as f:
        return json.load(f)


def predict_label(x_value: float) -> dict:
    params = load_params()
    coef = float(params["coef"])
    intercept = float(params["intercept"])
    version = params.get("model_version", "v1.0")

    z = coef * float(x_value) + intercept
    p_high = 1.0 / (1.0 + math.exp(-z))
    label = "high" if p_high >= 0.5 else "low"

    return {
        "prob_high": p_high,
        "label": label,
        "model_version": version,
    }
