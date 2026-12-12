"""Reproduce the V19 submission and evaluate its ungated share predictions."""
import json
from collections import defaultdict

import numpy as np

from featurize import featurize
from featurize2 import featurize_v2
from featurize3 import featurize_v3
from make_submission_v14 import MANIFEST, main, model_predictions


def predict(windows, model_dir, threads=1, include_score=False):
    manifest = json.loads(MANIFEST.read_text())
    selected = [model for model in manifest["models"] if include_score or model["role"] == "share"]
    extractors = {520: featurize, 695: featurize_v2, 905: featurize_v3}
    shares = defaultdict(list)
    score = None
    for model, pred in model_predictions(windows, model_dir, selected, extractors, threads):
        if model["role"] == "share":
            shares[model["group"], model["features"]].append(pred)
        else:
            score = pred

    # The original export averaged the two equally sized V14 subsets first.
    v14 = (np.mean(shares["V14", 520], axis=0) + np.mean(shares["V14", 695], axis=0)) / 2.0
    v16new = np.mean(shares["V16new", 905], axis=0)
    v17b = np.mean(shares["V17b", 905], axis=0)
    weights = manifest["group_weights"]
    blend = weights["V14"] * v14 + weights["V16new"] * v16new + weights["V17b"] * v17b
    return np.clip(blend, 0, 1), score


if __name__ == "__main__":
    main("V19", predict)
