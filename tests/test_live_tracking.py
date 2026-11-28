import sys
from pathlib import Path

import yaml

from src.dataset import make_split, write_split


def test_tracked_training_logs_params_and_every_epoch(cfg, tmp_path, monkeypatch):
    import mlflow
    from mlflow.tracking import MlflowClient

    from src import train

    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()          # temporary store: the real one is untouched
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    train_paths, val_paths, _ = make_split(cfg["data"]["raw_dir"], 5, 42)
    write_split(train_paths, Path(cfg["data"]["splits_dir"]) / "train.txt")
    write_split(val_paths, Path(cfg["data"]["splits_dir"]) / "val.txt")
    cfg["train"]["epochs"] = 2
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path), "--track", "--run-name", "smallcnn_repro"])
    train.main()

    results = Path(cfg["output"]["results_dir"])
    assert (results / "smallcnn_repro_best.pt").exists() and not (results / "smallcnn_best.pt").exists()
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("cifake-robustness")
    (run,) = client.search_runs([exp.experiment_id])
    assert run.data.tags["logged"] == "live" and run.data.params["train.lr"] == "0.001"
    assert [m.step for m in client.get_metric_history(run.info.run_id, "epoch_val_auc")] == [1, 2]
    assert "best_val_auc" in run.data.metrics
