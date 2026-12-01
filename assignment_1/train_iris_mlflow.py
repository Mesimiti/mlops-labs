import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_validate_data(test_size: float = 0.2, random_state: int = 42):
    """Load Iris dataset, run sanity checks, and return stratified train/test splits."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    assert not df.isnull().any().any(), "Sanity check failed: missing values found."
    assert len(df) == 150, f"Sanity check failed: expected 150 rows, got {len(df)}."

    X = df[iris.feature_names]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(
        f"[Sanity Check] Train: {X_train.shape}, Test: {X_test.shape}, "
        f"Classes: {list(iris.target_names)}"
    )
    return X_train, X_test, y_train, y_test


def train_and_log_model(
    C: float = 1.0,
    max_iter: int = 200,
    solver: str = "lbfgs",
    test_size: float = 0.2,
    random_state: int = 42,
    experiment_name: str = "iris_logistic_regression_mlops",
):
    """Train Logistic Regression on Iris and log params, metrics, and model to MLflow."""
    X_train, X_test, y_train, y_test = load_and_validate_data(
        test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"logreg_C_{C}_iter_{max_iter}") as run:
        params = {
            "model_type": "LogisticRegression",
            "C": C,
            "max_iter": max_iter,
            "solver": solver,
            "test_size": test_size,
            "random_state": random_state,
            "feature_scaling": "StandardScaler",
        }
        mlflow.log_params(params)

        model = LogisticRegression(
            C=C, max_iter=max_iter, solver=solver, random_state=random_state
        )
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        assert y_pred.shape == y_test.shape, "Prediction shape mismatch."

        metrics = {
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision_macro": float(
                precision_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_recall_macro": float(
                recall_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_f1_macro": float(
                f1_score(y_test, y_pred, average="macro", zero_division=0)
            ),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(sk_model=model, artifact_path="iris_logreg_model")

        print(
            f"[Logged Run] {run.info.run_id} | C={C} | "
            f"Acc={metrics['test_accuracy']:.4f} | F1={metrics['test_f1_macro']:.4f}"
        )


if __name__ == "__main__":
    for c_val in [0.1, 1.0, 10.0]:
        train_and_log_model(C=c_val, max_iter=200)
