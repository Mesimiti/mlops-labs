import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

PARAMS_PATH = Path(__file__).parent / "model_params.json"


def main():
    X = np.array([[1], [2], [3], [5], [8], [9], [10], [12], [15], [20]], dtype=float)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])

    assert len(X) == len(y) and len(X) > 0, "Sanity check failed: invalid dataset shape."

    model = LogisticRegression()
    model.fit(X, y)

    coef = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])
    params = {
        "model_version": "v1.0",
        "coef": coef,
        "intercept": intercept,
    }

    with open(PARAMS_PATH, "w") as f:
        json.dump(params, f, indent=2)

    print(f"Saved model parameters to {PARAMS_PATH}")
    print(params)


if __name__ == "__main__":
    main()
