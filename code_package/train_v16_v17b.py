"""Train the V16new and V17b members of V19 with the original fixed seeds."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from featurize3 import featurize_v3

PRIOR_A = (0.50, 0.01, 0.60)
SEEDS = {"V16": (71, 72, 73), "V17b": (84, 85, 86)}


def load_vtuad(path, n_eval=0):
    with np.load(path) as data:
        levels, meta = data["tol"], data["meta"]
    clips = sorted(set(meta[:, 0]))
    if n_eval:
        clips = clips[:-n_eval]
    return {str(clip): np.unique(levels[meta[:, 0] == clip], axis=0) for clip in clips}


def assemble(pools, n_windows, rng):
    classes = list(pools)
    weights = np.array([sum(len(rows) for rows in pools[key].values()) for key in classes], dtype=float)
    weights /= weights.sum()
    windows = []
    for _ in range(n_windows):
        key = classes[rng.choice(len(classes), p=weights)]
        clips = list(pools[key])
        parts, total = [], 0
        while total < 15:
            clip = clips[rng.integers(0, len(clips))]
            minutes = pools[key][clip]
            take = min(5, len(minutes), 15 - total)
            start = int(rng.integers(0, max(1, len(minutes) - take + 1)))
            parts.append(minutes[start:start + take])
            total += take
        windows.append(np.vstack(parts)[:15])
    return np.stack(windows)


def mix(background, vessel, rng, zero_mass):
    _, low, high = PRIOR_A
    n = len(background)
    background_energy = 10.0 ** (background / 10.0)
    vessel_energy = 10.0 ** (vessel / 10.0)
    background_total = background_energy.sum(axis=(1, 2))
    vessel_total = vessel_energy.sum(axis=(1, 2))
    u = rng.random(n)
    share = np.where(u < zero_mass, 0.0, rng.uniform(low, high, size=n))
    scale = np.where(share > 0, (share / np.maximum(1 - share, 1e-9))
                     * (background_total / np.maximum(vessel_total, 1e-300)), 0.0)
    mixture = background_energy + scale[:, None, None] * vessel_energy
    labels = (scale * vessel_total) / np.maximum(background_total + scale * vessel_total, 1e-300)
    levels = 10 * np.log10(np.maximum(mixture, 1e-300))
    levels[rng.random(levels.shape) < 0.033] = np.nan
    return levels.astype(np.float32), labels.astype(np.float32)


def rank01(values):
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values))
    return ranks / max(len(values) - 1, 1)


def hard_band(windows, train_pool):
    """Recreate the p80–p98 training background band from prep_v17_hardband.py."""
    energy = 10.0 ** (windows / 10.0)
    minute_totals = np.nansum(energy, axis=2)
    total = minute_totals.sum(axis=1)
    minute_shares = minute_totals / np.maximum(total[:, None], 1e-300)
    entropy = -(np.nansum(np.where(np.isnan(minute_shares), 0.0,
                                  minute_shares * np.log(np.maximum(minute_shares, 1e-300))),
                         axis=1) / np.log(15.0))
    largest_share = np.nanmax(minute_totals, axis=1) / np.maximum(total, 1e-300)
    scores = (0.65 * rank01(-entropy) + 0.35 * rank01(largest_share))[train_pool]
    p80, p98 = np.quantile(scores, [0.80, 0.98])
    return train_pool[(scores >= p80) & (scores < p98)]


class TrainingMixtures:
    def __init__(self, work, use_hard_band):
        with np.load(work / "windows_all.npz") as data:
            self.windows = data["W"]
            self.train_pool = np.flatnonzero(data["block"] < 4)
            vesselness = data["vessel"][self.train_pool]
        self.vessel_pool = self.train_pool[vesselness >= np.quantile(vesselness, 0.85)]
        self.hard_pool = hard_band(self.windows, self.train_pool) if use_hard_band else None
        self.vtuad = {
            "tanker": load_vtuad(work / "vtuad_tanker_tol.npz"),
            "cargo": load_vtuad(work / "vtuad_cargo_tol.npz", n_eval=20),
            "passenger": load_vtuad(work / "vtuad_passenger_tol.npz", n_eval=14),
        }

    def local_vessel(self, background, rng):
        n = len(background)
        indices = rng.choice(self.vessel_pool, size=n)
        same = background == indices
        while same.any():
            indices[same] = rng.choice(self.vessel_pool, size=int(same.sum()))
            same = background == indices
        vessel = self.windows[indices].astype(np.float64)
        roll = rng.random(n) < 0.5
        for index in np.flatnonzero(roll):
            vessel[index] = np.roll(vessel[index], int(rng.integers(1, 15)), axis=0)
        return vessel

    def sample(self, n, rng, soft_tilt):
        n_vtuad = int(round(n * 0.5))
        mixtures, labels = [], []
        for source_n, external in ((n - n_vtuad, False), (n_vtuad, True)):
            if soft_tilt:
                n_zero = int(round(source_n * PRIOR_A[0]))
                parts = ((n_zero, 1.0, 0.20), (source_n - n_zero, 0.0, 0.10))
            else:
                parts = ((source_n, PRIOR_A[0], 0.0),)
            for size, zero_mass, hard_fraction in parts:
                if not size:
                    continue
                if soft_tilt:
                    n_hard = int(round(size * hard_fraction))
                    hard = rng.choice(self.hard_pool, size=n_hard) if n_hard else np.array([], dtype=int)
                    background = np.concatenate([hard, rng.choice(self.train_pool, size=size - n_hard)])
                    rng.shuffle(background)
                else:
                    background = rng.choice(self.train_pool, size=size)
                if external:
                    vessel = assemble(self.vtuad, size, rng).astype(np.float64)
                else:
                    vessel = self.local_vessel(background, rng)
                levels, shares = mix(self.windows[background].astype(np.float64), vessel, rng, zero_mass)
                mixtures.append(levels)
                labels.append(shares)
        return np.concatenate(mixtures), np.concatenate(labels)


def train_seed(stage, seed, path, mixtures):
    rng = np.random.default_rng(seed * 10 + ord("A"))
    soft_tilt = stage == "V17b"
    print(f"Training {stage} seed {seed} (905 features)", flush=True)
    training, training_share = mixtures.sample(50_000, rng, soft_tilt)
    validation, validation_share = mixtures.sample(8_000, rng, soft_tilt)
    training_features, _ = featurize_v3(training)
    validation_features, _ = featurize_v3(validation)
    dtr = lgb.Dataset(training_features, label=training_share)
    dva = lgb.Dataset(validation_features, label=validation_share, reference=dtr)
    params = dict(objective="regression", metric="rmse", learning_rate=0.05,
                  num_leaves=63, min_data_in_leaf=40, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, seed=seed,
                  verbose=-1, num_threads=2)
    reg = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    temp_path = path.with_suffix(".tmp")
    reg.save_model(str(temp_path), num_iteration=reg.best_iteration)
    temp_path.replace(path)
    print(f"Saved {path} at iteration {reg.best_iteration}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    args = parser.parse_args()
    pending = []
    for stage, seeds in SEEDS.items():
        for seed in seeds:
            path = args.work_dir / f"model_share_v2_{stage}_s{seed}.txt"
            if path.is_file():
                print(f"Using existing {path}", flush=True)
            else:
                pending.append((stage, seed, path))
    if pending:
        mixtures = TrainingMixtures(args.work_dir, use_hard_band=any(stage == "V17b" for stage, _, _ in pending))
        for stage, seed, path in pending:
            train_seed(stage, seed, path, mixtures)


if __name__ == "__main__":
    main()
