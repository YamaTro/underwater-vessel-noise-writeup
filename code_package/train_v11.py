"""V14 model training stage from experiment_v11.py (through model export)."""
import numpy as np
import lightgbm as lgb
from featurize import featurize
from featurize2 import featurize_v2

PRIOR_A = (0.50, 0.01, 0.60)

d = np.load("work/windows_all.npz")
W, site, block, vessel = d["W"], d["site"], d["block"], d["vessel"]
train_pool = np.where(block < 4)[0]


def load_vtuad(path):
    z = np.load(path)
    T, meta = z["tol"], z["meta"]
    out = {}
    for clip in sorted(set(meta[:, 0])):
        rows = T[meta[:, 0] == clip]
        out[str(clip)] = np.unique(rows, axis=0)
    return out


def split_eval(pool_dict, n_eval=20):
    ids = sorted(pool_dict.keys())
    eval_ids = set(ids[-n_eval:])
    return ({k: v for k, v in pool_dict.items() if k not in eval_ids},
            {k: v for k, v in pool_dict.items() if k in eval_ids})


tanker = load_vtuad("work/vtuad_tanker_tol.npz")
cargo = load_vtuad("work/vtuad_cargo_tol.npz")
passenger = load_vtuad("work/vtuad_passenger_tol.npz")
train_cargo, eval_cargo = split_eval(cargo, 20)
train_pass, eval_pass = split_eval(passenger, 14)
train_pools = {"tanker": tanker, "cargo": train_cargo, "passenger": train_pass}


def assemble(pool_dict, n_win, rng, block_len=5):
    classes = list(pool_dict.keys())
    weights = np.array([sum(len(v) for v in pool_dict[c].values()) for c in classes], dtype=float)
    weights /= weights.sum()
    wins = []
    for _ in range(n_win):
        cls = classes[rng.choice(len(classes), p=weights)]
        clips = list(pool_dict[cls].keys())
        parts, total = [], 0
        while total < 15:
            clip = clips[rng.integers(0, len(clips))]
            mins = pool_dict[cls][clip]
            take = min(block_len, len(mins), 15 - total)
            start = int(rng.integers(0, max(1, len(mins) - take + 1)))
            parts.append(mins[start:start + take])
            total += take
        wins.append(np.vstack(parts)[:15])
    return np.stack(wins)


def vessel_idx(pool):
    thr = np.quantile(vessel[pool], 0.85)
    return pool[vessel[pool] >= thr]


def _mix(B, V, n, rng, prior):
    p_zero, lo, hi = prior
    Bl = 10.0 ** (B / 10.0)
    Vl = 10.0 ** (V / 10.0)
    EB = Bl.sum(axis=(1, 2))
    EV = Vl.sum(axis=(1, 2))
    u = rng.random(n)
    s = np.where(u < p_zero, 0.0, rng.uniform(lo, hi, size=n))
    alpha = np.where(s > 0, (s / np.maximum(1 - s, 1e-9)) * (EB / np.maximum(EV, 1e-300)), 0.0)
    M = Bl + alpha[:, None, None] * Vl
    share = (alpha * EV) / np.maximum(EB + alpha * EV, 1e-300)
    Mdb = 10 * np.log10(np.maximum(M, 1e-300))
    mask = rng.random(Mdb.shape) < 0.033
    Mdb[mask] = np.nan
    return Mdb.astype(np.float32), share.astype(np.float32), (s > 0).astype(np.int32)


def synth_mixed(pool, n, rng, prior, vtuad_frac=0.5):
    vpool = vessel_idx(pool)
    n_vt = int(round(n * vtuad_frac))
    n_sa = n - n_vt
    out_w, out_s, out_a = [], [], []
    if n_sa:
        bg = rng.choice(pool, size=n_sa)
        vs = rng.choice(vpool, size=n_sa)
        same = bg == vs
        while same.any():
            vs[same] = rng.choice(vpool, size=int(same.sum()))
            same = bg == vs
        B = W[bg].astype(np.float64)
        V = W[vs].astype(np.float64)
        roll = rng.random(n_sa) < 0.5
        for i in np.where(roll)[0]:
            V[i] = np.roll(V[i], int(rng.integers(1, 15)), axis=0)
        w, s, a = _mix(B, V, n_sa, rng, prior)
        out_w.append(w); out_s.append(s); out_a.append(a)
    if n_vt:
        bg = rng.choice(pool, size=n_vt)
        V = assemble(train_pools, n_vt, rng)
        w, s, a = _mix(W[bg].astype(np.float64), V.astype(np.float64), n_vt, rng, prior)
        out_w.append(w); out_s.append(s); out_a.append(a)
    return (np.concatenate(out_w), np.concatenate(out_s), np.concatenate(out_a))

params = lambda seed: dict(objective="regression", metric="rmse", learning_rate=0.05,
                           num_leaves=63, min_data_in_leaf=40, feature_fraction=0.8,
                           bagging_fraction=0.8, bagging_freq=1, seed=seed,
                           verbose=-1, num_threads=2)

for seed in (51, 52, 53):
    rng = np.random.default_rng(seed * 10 + ord("A"))
    print(f"training V11 seed {seed} (695 features) ...", flush=True)
    Xtr_w, ytr, atr = synth_mixed(train_pool, 50000, rng, PRIOR_A, 0.5)
    Xva_w, yva, ava = synth_mixed(train_pool, 8000, rng, PRIOR_A, 0.5)
    Xtr, _ = featurize_v2(Xtr_w)
    Xva, _ = featurize_v2(Xva_w)
    dtr = lgb.Dataset(Xtr, label=ytr)
    dva = lgb.Dataset(Xva, label=yva, reference=dtr)
    reg = lgb.train(params(seed), dtr, num_boost_round=1500, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    print(f"V11 seed {seed} best_iter {reg.best_iteration}", flush=True)
    reg.save_model(f"work/model_share_v2_V11_s{seed}.txt", num_iteration=reg.best_iteration)
