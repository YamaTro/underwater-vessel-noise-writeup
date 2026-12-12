"""Equal-weight, ungated V14 inference and synthetic holdout evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from featurize import featurize
from featurize2 import featurize_v2

MANIFEST = Path(__file__).with_name("model_manifest.json")
HOLDOUTS = (
    "sa_lowshare_holdout",
    "cargo_lowshare_holdout",
    "passenger_lowshare_holdout",
    "sa_partial_holdout",
    "cargo_partial_holdout",
)
SHARE = "share_added_vessel"
SCORE = "score_added_vessel"


def model_predictions(windows, model_dir, models, feature_extractors, threads):
    if windows.ndim != 3 or windows.shape[1:] != (15, 25):
        raise ValueError("Expected (windows, 15 minutes, 25 bands)")
    model_dir = Path(model_dir)
    for model in models:
        path = model_dir / model["file"]
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. See README.md to regenerate the models.")
    features = {width: extract(windows)[0] for width, extract in feature_extractors.items()}
    for model in models:
        booster = lgb.Booster(model_file=str(model_dir / model["file"]))
        matrix = features[model["features"]]
        if booster.num_feature() != matrix.shape[1]:
            raise ValueError(f'Wrong feature count for {model["file"]}')
        yield model, np.clip(booster.predict(matrix, num_threads=threads), 0, 1)


def predict(windows, model_dir, threads=1, include_score=False):
    models = json.loads(MANIFEST.read_text())["models"]
    selected = [model for model in models if model["group"] == "V14"
                or (include_score and model["role"] == "diagnostic")]
    shares = []
    score = None
    for model, pred in model_predictions(windows, model_dir, selected,
                                         {520: featurize, 695: featurize_v2}, threads):
        if model["role"] == "share":
            shares.append(pred)
        else:
            score = pred
    return np.mean(shares, axis=0), score


def submit(test_path, sample_path, output, model_dir, threads, predictor=predict):
    test = pd.read_csv(test_path, dtype={"ID": str})
    sample = pd.read_csv(sample_path, dtype={"ID": str})
    if (len(test) != len(sample) or test["ID"].isna().any() or sample["ID"].isna().any()
            or set(test["ID"]) != set(sample["ID"])):
        raise ValueError("Test and sample submission must have the same IDs")
    fields = test.drop(columns="ID").to_numpy(dtype=np.float32)
    if fields.shape[1] != 375:
        raise ValueError("Expected 375 minute-major acoustic fields in Test.csv")
    shares, scores = predictor(fields.reshape(-1, 15, 25), model_dir, threads, include_score=True)
    preds = pd.DataFrame({"ID": test["ID"], SHARE: shares, SCORE: scores})
    sub = sample[["ID"]].merge(preds, on="ID", how="left", validate="one_to_one", sort=False)
    if not sub["ID"].equals(sample["ID"].reset_index(drop=True)):
        raise ValueError("Submission ID order differs from the sample")
    values = sub[[SHARE, SCORE]].to_numpy()
    if not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
        raise ValueError("Predictions must be finite and in [0, 1]")
    sub.to_csv(output, index=False)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"{output}: {len(sub)} rows, mean share {shares.mean():.8f}, SHA-256 {digest}")


def evaluate(paths, output, model_dir, threads, predictor=predict, version="V14"):
    results = {}
    for path in paths:
        with np.load(path) as data:
            y = data["share"]
            shares, _ = predictor(data["W"], model_dir, threads)
        rmse = float(np.sqrt(np.mean((shares - y) ** 2)))
        results[path.stem] = {
            "n": len(y), "rmse": rmse, "raw_1_minus_rmse": 1 - rmse,
            "mean_true": float(y.mean()), "mean_pred": float(shares.mean()),
            "mean_bias": float(shares.mean() - y.mean()),
        }
    result = json.dumps({version: {"holdouts": results}}, indent=2)
    if output is not None:
        output.write_text(result + "\n")
    print(result)


def main(version="V14", predictor=predict):
    parser = argparse.ArgumentParser(description=f"Ungated {version} inference and synthetic holdout evaluation.")
    parser.add_argument("--model-dir", type=Path, default=Path("work"))
    parser.add_argument("--threads", type=int, default=1)
    commands = parser.add_subparsers(dest="command", required=True)
    submission = commands.add_parser("submit")
    submission.add_argument("--test", type=Path, default=Path("data/Test.csv"))
    submission.add_argument("--sample", type=Path, default=Path("data/sample_submission.csv"))
    submission.add_argument("--output", type=Path, default=Path(f"submission_{version.lower()}.csv"))
    inventory = commands.add_parser("evaluate")
    inventory.add_argument("holdouts", nargs="*", type=Path)
    inventory.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "submit":
        submit(args.test, args.sample, args.output, args.model_dir, args.threads, predictor)
    else:
        paths = args.holdouts or [Path("work") / f"{name}.npz" for name in HOLDOUTS]
        evaluate(paths, args.output, args.model_dir, args.threads, predictor, version)


if __name__ == "__main__":
    main()
