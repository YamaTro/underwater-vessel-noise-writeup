"""Recreate the original five V14 synthetic holdouts without training."""
import numpy as np


def build_lowshare():
    SEED = 7
    rng = np.random.default_rng(SEED)

    d = np.load("work/windows_all.npz")
    W, block, vessel = d["W"], d["block"], d["vessel"]
    eval_pool = np.where(block == 4)[0]


    def load_vtuad(path):
        z = np.load(path)
        T, meta = z["tol"], z["meta"]
        out = {}
        for clip in sorted(set(meta[:, 0])):
            rows = T[meta[:, 0] == clip]
            out[str(clip)] = np.unique(rows, axis=0)
        return out


    cargo = load_vtuad("work/vtuad_cargo_tol.npz")
    cargo_ids = sorted(cargo.keys())
    eval_cargo = {k: v for k, v in cargo.items() if k in set(cargo_ids[-20:])}


    def assemble(pool_dict, n_win, rng, block_len=5):
        wins = []
        for _ in range(n_win):
            clips = list(pool_dict.keys())
            parts, total = [], 0
            while total < 15:
                clip = clips[rng.integers(0, len(clips))]
                mins = pool_dict[clip]
                take = min(block_len, len(mins), 15 - total)
                start = int(rng.integers(0, max(1, len(mins) - take + 1)))
                parts.append(mins[start:start + take])
                total += take
            wins.append(np.vstack(parts)[:15])
        return np.stack(wins)


    def _mix(B, V, n, rng):
        Bl = 10.0 ** (B / 10.0)
        Vl = 10.0 ** (V / 10.0)
        EB = Bl.sum(axis=(1, 2))
        EV = Vl.sum(axis=(1, 2))
        u = rng.random(n)
        s = np.where(u < 0.50, 0.0, rng.uniform(0.01, 0.60, size=n))
        alpha = np.where(s > 0, (s / np.maximum(1 - s, 1e-9)) * (EB / np.maximum(EV, 1e-300)), 0.0)
        M = Bl + alpha[:, None, None] * Vl
        share = (alpha * EV) / np.maximum(EB + alpha * EV, 1e-300)
        Mdb = 10 * np.log10(np.maximum(M, 1e-300))
        mask = rng.random(Mdb.shape) < 0.033
        Mdb[mask] = np.nan
        return Mdb.astype(np.float32), share.astype(np.float32), (s > 0).astype(np.int32)


    def synth_sa_lowshare(n, rng):
        vpool = eval_pool[vessel[eval_pool] >= np.quantile(vessel[eval_pool], 0.85)]
        bg = rng.choice(eval_pool, size=n)
        vs = rng.choice(vpool, size=n)
        same = bg == vs
        while same.any():
            vs[same] = rng.choice(vpool, size=int(same.sum()))
            same = bg == vs
        V = W[vs].astype(np.float64)
        roll = rng.random(n) < 0.5
        for i in np.where(roll)[0]:
            V[i] = np.roll(V[i], int(rng.integers(1, 15)), axis=0)
        return _mix(W[bg].astype(np.float64), V, n, rng)


    def synth_cargo_lowshare(n, rng):
        bg = rng.choice(eval_pool, size=n)
        V = assemble(eval_cargo, n, rng)
        return _mix(W[bg].astype(np.float64), V.astype(np.float64), n, rng)

    for name, synthesize in (("sa_lowshare", synth_sa_lowshare), ("cargo_lowshare", synth_cargo_lowshare)):
        w, y, a = synthesize(2000, rng)
        np.savez_compressed(f"work/{name}_holdout.npz", W=w, share=y, added=a)


def build_passenger():
    d = np.load("work/windows_all.npz")
    W, site, block, vessel = d["W"], d["site"], d["block"], d["vessel"]
    train_pool = np.where(block < 4)[0]
    eval_pool = np.where(block == 4)[0]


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
    print(f"train pools: tanker {len(tanker)} clips, cargo {len(train_cargo)} clips, "
          f"passenger {len(train_pass)} clips; eval: cargo {len(eval_cargo)}, passenger {len(eval_pass)}", flush=True)


    def assemble(pool_dict, n_win, rng, block_len=5):
        classes = list(pool_dict.keys())
        weights = np.array([sum(len(v) for v in pool_dict[c].values()) for c in classes], dtype=float)
        weights /= weights.sum()
        print("assemble class weights:", dict(zip(classes, np.round(weights, 3))), flush=True)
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


    def _mix(B, V, n, rng):
        Bl = 10.0 ** (B / 10.0)
        Vl = 10.0 ** (V / 10.0)
        EB = Bl.sum(axis=(1, 2))
        EV = Vl.sum(axis=(1, 2))
        u = rng.random(n)
        s = np.where(u < 0.50, 0.0, rng.uniform(0.01, 0.60, size=n))
        alpha = np.where(s > 0, (s / np.maximum(1 - s, 1e-9)) * (EB / np.maximum(EV, 1e-300)), 0.0)
        M = Bl + alpha[:, None, None] * Vl
        share = (alpha * EV) / np.maximum(EB + alpha * EV, 1e-300)
        Mdb = 10 * np.log10(np.maximum(M, 1e-300))
        mask = rng.random(Mdb.shape) < 0.033
        Mdb[mask] = np.nan
        return Mdb.astype(np.float32), share.astype(np.float32), (s > 0).astype(np.int32)


    rng_h = np.random.default_rng(11)
    bg = rng_h.choice(eval_pool, size=2000)
    Vpg = assemble({"passenger": eval_pass}, 2000, rng_h)
    w_pg, y_pg, a_pg = _mix(W[bg].astype(np.float64), Vpg.astype(np.float64), 2000, rng_h)
    np.savez_compressed("work/passenger_lowshare_holdout.npz", W=w_pg, share=y_pg, added=a_pg)


def build_partial():
    d = np.load("work/windows_all.npz")
    W, site, block, vessel = d["W"], d["site"], d["block"], d["vessel"]
    train_pool = np.where(block < 4)[0]
    eval_pool = np.where(block == 4)[0]


    def load_vtuad(path):
        z = np.load(path)
        T, meta = z["tol"], z["meta"]
        out = {}
        for clip in sorted(set(meta[:, 0])):
            rows = T[meta[:, 0] == clip]
            out[str(clip)] = np.unique(rows, axis=0)
        return out


    tanker = load_vtuad("work/vtuad_tanker_tol.npz")
    cargo = load_vtuad("work/vtuad_cargo_tol.npz")
    cargo_ids = sorted(cargo.keys())
    eval_cargo_ids = set(cargo_ids[-20:])
    train_cargo = {k: v for k, v in cargo.items() if k not in eval_cargo_ids}
    eval_cargo = {k: v for k, v in cargo.items() if k in eval_cargo_ids}
    train_pools = {"tanker": tanker, "cargo": train_cargo}
    print(f"train pools: tanker {len(tanker)} clips, cargo {len(train_cargo)} clips", flush=True)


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


    def _mix_partial(B, V15, n, rng):
        """Vessel present only in a random contiguous sub-window.

        B, V15: (n,15,25) dB. For each example, L ~ U{3..12} minutes, start ~ U{0..15-L}.
        Share s is the vessel's energy fraction over the FULL window.
        """
        Bl = 10.0 ** (B / 10.0)
        Vl = np.zeros_like(Bl)
        L = rng.integers(3, 13, size=n)
        S0 = np.array([int(rng.integers(0, 16 - l)) for l in L])
        for i in range(n):
            Vl[i, S0[i]:S0[i] + L[i]] = 10.0 ** (V15[i, S0[i]:S0[i] + L[i]] / 10.0)
        EB = Bl.sum(axis=(1, 2))
        EV = Vl.sum(axis=(1, 2))
        u = rng.random(n)
        s = np.where(u < 0.50, 0.0, rng.uniform(0.01, 0.60, size=n))
        alpha = np.where(s > 0, (s / np.maximum(1 - s, 1e-9)) * (EB / np.maximum(EV, 1e-300)), 0.0)
        M = Bl + alpha[:, None, None] * Vl
        share = (alpha * EV) / np.maximum(EB + alpha * EV, 1e-300)
        Mdb = 10 * np.log10(np.maximum(M, 1e-300))
        mask = rng.random(Mdb.shape) < 0.033
        Mdb[mask] = np.nan
        return Mdb.astype(np.float32), share.astype(np.float32), (s > 0).astype(np.int32)


    def synth_partial(pool, n, rng, vtuad_frac=0.5, pool_dict=None):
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
            w, s, a = _mix_partial(B, V, n_sa, rng)
            out_w.append(w); out_s.append(s); out_a.append(a)
        if n_vt:
            bg = rng.choice(pool, size=n_vt)
            V = assemble(pool_dict, n_vt, rng)
            w, s, a = _mix_partial(W[bg].astype(np.float64), V.astype(np.float64), n_vt, rng)
            out_w.append(w); out_s.append(s); out_a.append(a)
        return (np.concatenate(out_w), np.concatenate(out_s), np.concatenate(out_a))


    rng_h = np.random.default_rng(11)
    w_sa, y_sa, a_sa = synth_partial(eval_pool, 2000, rng_h, 0.5, train_pools)
    np.savez_compressed("work/sa_partial_holdout.npz", W=w_sa, share=y_sa, added=a_sa)
    # cargo-partial holdout: vessel pool = eval-only cargo clips, backgrounds eval pool
    bg = rng_h.choice(eval_pool, size=2000)
    Vcg = assemble({"cargo": eval_cargo}, 2000, rng_h)
    w_cg, y_cg, a_cg = _mix_partial(W[bg].astype(np.float64), Vcg.astype(np.float64), 2000, rng_h)
    np.savez_compressed("work/cargo_partial_holdout.npz", W=w_cg, share=y_cg, added=a_cg)


if __name__ == "__main__":
    build_lowshare()
    build_passenger()
    build_partial()
