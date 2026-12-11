import argparse
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd

from utils.metrics import calculate_metrics, inverse_wind
from utils.project_dataset import WindowDataset


DEEP_MODELS = ("MultidimensionalCNN", "CNN2D", "LSTM", "GRU")
TREE_MODELS = ("RandomForest", "XGBoost")
MODELS = (*DEEP_MODELS, *TREE_MODELS, "Persistence")
HORIZONS = (1, 2, 3, 4)
SEEDS = (42, 2023, 2024, 2025, 3407)
BATCH_SIZE = 64
MAX_EPOCHS = 150
PATIENCE = 20
LEARNING_RATE = 0.001


def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def run_id(model, horizon, seed):
    return f"{model}_h{horizon}_seed{seed}"


def summarize_runs(root):
    metrics_dir = root / "results" / "metrics"
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((metrics_dir / "runs").glob("*.json"))
    ]
    metrics = pd.DataFrame(r["summary"] for r in records)
    if metrics.empty:
        raise ValueError("No completed runs in the output directory.")
    metrics = metrics.sort_values(["model", "horizon", "seed"])
    save_csv(metrics, metrics_dir / "run_summary.csv")
    save_csv(metrics.drop(columns="run_id"), metrics_dir / "metrics_by_seed.csv")
    per_city = pd.DataFrame(city for r in records for city in r["cities"])
    save_csv(per_city, metrics_dir / "city_metrics.csv")
    save_csv(metrics[metrics["model"] == "Persistence"], metrics_dir / "persistence_metrics.csv")
    return metrics


def save_run(root, model, horizon, seed, pred_scaled, dataset, scaler, cities, stats):
    identifier = run_id(model, horizon, seed)
    predicted = inverse_wind(pred_scaled, scaler)
    observed = dataset.Y_raw
    if predicted.shape != observed.shape or not np.isfinite(predicted).all():
        raise ValueError(f"{identifier} returned invalid predictions.")
    macro, per_city = calculate_metrics(observed, predicted)
    predictions = pd.DataFrame({
        "timestamp": np.repeat(dataset.target_timestamps, len(cities)),
        "city": np.tile(cities, len(dataset)),
        "y_true_mps": observed.ravel(),
        "y_pred_mps": predicted.ravel(),
        "residual_mps": (observed - predicted).ravel(),
        "model": model,
        "horizon": horizon,
        "seed": seed,
    })
    save_csv(predictions, root / "results" / "predictions" / f"{identifier}.csv")
    keys = dict(model=model, horizon=horizon, seed=str(seed))
    summary = {**keys, **macro, "test_windows": len(dataset), **stats, "run_id": identifier}
    city_rows = []
    for item in per_city:
        city_index = item.pop("city_index")
        city_rows.append({**keys, "city": cities[city_index], **item})
    marker = root / "results" / "metrics" / "runs" / f"{identifier}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps({"summary": summary, "cities": city_rows}, allow_nan=False),
                    encoding="utf-8")
    temp.replace(marker)
    print(f"Completed {identifier} | MAE={macro['MAE']:.5f} | "
          f"RMSE={macro['RMSE']:.5f} | R2={macro['R2']:.5f}", flush=True)


def train_tree(model, seed, train, valid, test, checkpoint, xgb_device):
    if model == "RandomForest":
        from sklearn import __version__ as model_version
        from sklearn.ensemble import RandomForestRegressor

        estimator = RandomForestRegressor(
            n_estimators=300, max_features=1.0, min_samples_leaf=2,
            random_state=seed, n_jobs=-1,
        )
    else:
        from sklearn.multioutput import MultiOutputRegressor
        from xgboost import XGBRegressor, __version__ as model_version

        estimator = MultiOutputRegressor(XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, objective="reg:squarederror", reg_lambda=1.0,
            random_state=seed, n_jobs=-1, tree_method="hist", device=xgb_device,
        ))
    start = time.perf_counter()
    estimator.fit(train.X.reshape(len(train), -1), train.Y)
    elapsed = time.perf_counter() - start
    val_loss = float(np.abs(estimator.predict(valid.X.reshape(len(valid), -1)) - valid.Y).mean())
    start = time.perf_counter()
    predicted = estimator.predict(test.X.reshape(len(test), -1)).astype(np.float32)
    inference = time.perf_counter() - start
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temp = checkpoint.with_suffix(".tmp")
    joblib.dump(estimator, temp, compress=3)
    temp.replace(checkpoint)
    return predicted, {
        "elapsed_seconds": elapsed, "inference_seconds": inference,
        "best_val_loss": val_loss, "checkpoint_bytes": checkpoint.stat().st_size,
        "device": "cpu" if model == "RandomForest" else xgb_device,
        "model_version": model_version, "python_version": platform.python_version(),
    }


def read_splits(horizon, sanity):
    datasets = []
    with np.load("data/processed/knmi_splits.npz", allow_pickle=False) as data:
        for split in ("train", "valid", "test"):
            # Sanity checks only use development data, including the inference probe.
            source = "valid" if sanity and split == "test" else split
            keys = ("x", "y_scaled", "y_raw", "timestamps")
            arrays = [data[f"{source}_{k}"] for k in keys]
            if sanity:
                a, b = (512, 656) if split == "test" else (0, 272)
                arrays = [a1[a:b] for a1 in arrays]
            datasets.append(WindowDataset(*arrays, horizon))
        cities = data["city_names"].tolist()
    return datasets, cities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=(*MODELS, "all"), default=["all"])
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--xgb-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    root = Path(".")
    if args.sanity:
        root = Path(".sanity_cuda" if args.device == "cuda" else ".sanity")
    if args.summarize:
        print(f"Summarized {len(summarize_runs(root))} completed runs.")
        return
    models = MODELS if "all" in args.models else tuple(dict.fromkeys(args.models))
    horizons, seeds = args.horizons, args.seeds
    if args.sanity:
        from utils.deep_training import check_shapes

        check_shapes(args.device)
        models, horizons, seeds = ("MultidimensionalCNN",), (1,), (42,)

    scaler = joblib.load("data/processed/feature_scaler.pkl")
    for horizon in horizons:
        (train, valid, test), cities = read_splits(horizon, args.sanity)
        print(f"h={horizon}: train={len(train)}, valid={len(valid)}, test={len(test)}", flush=True)
        for model in models:
            for seed in ("baseline",) if model == "Persistence" else seeds:
                identifier = run_id(model, horizon, seed)
                marker = root / "results" / "metrics" / "runs" / f"{identifier}.json"
                if marker.exists():
                    print(f"Already completed {identifier}", flush=True)
                    continue
                checkpoint = root / "checkpoints" / model / identifier
                print(f"Starting {identifier}", flush=True)
                if model in DEEP_MODELS:
                    from utils.deep_training import train_deep

                    predicted, stats = train_deep(
                        model, horizon, seed, train, valid, test, checkpoint / "best.pt",
                        root / "logs" / "epoch_logs" / f"{identifier}.csv",
                        args.device, max_epochs=2 if args.sanity else MAX_EPOCHS,
                    )
                elif model in TREE_MODELS:
                    predicted, stats = train_tree(
                        model, seed, train, valid, test, checkpoint / "model.joblib", args.xgb_device,
                    )
                else:
                    start = time.perf_counter()
                    predicted = test.X[:, :, -1, 0].copy()
                    stats = {"elapsed_seconds": 0.0, "inference_seconds": time.perf_counter()-start}
                save_run(root, model, horizon, seed, predicted, test, scaler, cities, {
                    "train_windows": len(train), "valid_windows": len(valid), **stats,
                })


if __name__ == "__main__":
    main()
