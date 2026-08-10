"""Register the best run as a versioned model and promote it to Production."""

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from evaluate import find_best_run

MODEL_NAME = "house-price-model"


def register_and_promote() -> None:
    """Register the best model and promote it to Production."""

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    best_run_id = find_best_run()
    model_uri = f"runs:/{best_run_id}/model"

    print(f"\nRegistering model from: {model_uri}")

    client = MlflowClient()

    # Register the model
    result = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )

    # Wait until registration is complete
    for _ in range(10):
        mv = client.get_model_version(MODEL_NAME, result.version)

        if mv.status == "READY":
            break

        time.sleep(1)

    # Promote to Production
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=result.version,
        stage="Production",
        archive_existing_versions=True,
    )

    print(f"✅ Version {result.version} promoted to Production")

    # Save a pickle copy for the API
    Path("../models").mkdir(exist_ok=True)

    loaded = mlflow.sklearn.load_model(model_uri)
    joblib.dump(loaded, "../models/best_model.pkl")

    print("✅ Saved models/best_model.pkl for API use")


if __name__ == "__main__":
    register_and_promote()