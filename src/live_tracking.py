"""Live MLflow tracking for train.py (python -m src.train --track).

Logs to the same MLflow store and experiment as src/track.py ("cifake-robustness"), so live runs appear next to
the imported ones in `mlflow ui`. Each live run is tagged logged=live; parameters are logged when training starts
and each epoch's metrics are logged as soon as the epoch finishes.
"""

from __future__ import annotations

import json


def _flatten(d: dict, prefix: str = "") -> dict[str, str]:
    """Nested config -> flat {"train.lr": "0.001", ...} for mlflow.log_params."""
    flat = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        elif value is not None:
            flat[name] = json.dumps(value) if isinstance(value, (list, tuple)) else str(value)
    return flat


class LiveTracker:
    def __init__(self, cfg: dict, run_name: str, config_path):
        import mlflow  # imported here so training without --track never needs MLflow

        self.mlflow = mlflow
        mlflow.set_experiment("cifake-robustness")
        mlflow.start_run(run_name=run_name)
        mlflow.set_tags({"model": cfg["train"]["model"], "run_name": run_name, "logged": "live"})
        mlflow.log_params(_flatten(cfg))
        mlflow.log_artifact(str(config_path))

    def log_epoch(self, epoch: int, record: dict) -> None:
        metrics = {f"epoch_{k}": float(v) for k, v in record.items() if k != "epoch" and isinstance(v, (int, float))}
        self.mlflow.log_metrics(metrics, step=epoch)

    def finish(self, best_epoch: int, best_val_auc: float, history_path) -> None:
        self.mlflow.log_metrics({"best_val_auc": best_val_auc, "best_epoch": best_epoch})
        self.mlflow.log_artifact(str(history_path))
        self.mlflow.end_run()
