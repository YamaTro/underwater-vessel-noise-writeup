"""V16 feature set (2026-12-02): featurize_v2 (695) + ~210 new features.

Why: Neon's roadmap priority 3 (NEON-20261202-UNDERWATER-V13-REGRESSION) —
features that react weakly to broadband non-stationary background noise:
narrowband tonal prominence, spectral flatness/entropy, level-invariant
band ratios, and robust median-based temporal statistics. The 520->695
expansion transferred to Public; this extends the same axis.
All new features are NaN-safe (nan-aware ops) and computed from the same
15x25 dB window. featurize.py / featurize2.py are untouched: old models
depend on their exact columns. featurize_v3 returns (X, names) with
695 + N_NEW columns.
"""
import numpy as np
from featurize2 import featurize_v2

N_BASE2 = 695


def featurize_v3(W):
    X2, names2 = featurize_v2(W)
    W = np.asarray(W, dtype=np.float64)
    n = len(W)
    E = 10.0 ** (W / 10.0)          # linear energy, NaN where W is NaN
    feats, names = [], []

    minute_tot = np.nansum(E, axis=2)                       # (n,15)
    tot_E = minute_tot.sum(axis=1)
    p_band = E / np.maximum(minute_tot[:, :, None], 1e-300)  # (n,15,25), NaN-safe-ish

    with np.errstate(invalid="ignore", divide="ignore"):
        # 1. per-minute spectral flatness: geomean / mean over bands (15)
        logE = np.log(np.maximum(E, 1e-300))
        geo = np.exp(np.nanmean(logE, axis=2))
        arith = np.nanmean(E, axis=2)
        flat = geo / np.maximum(arith, 1e-300)
        flat = np.where(np.isfinite(flat), flat, 0.0)
        feats.append(flat)
        names += [f"flat_min_{i}" for i in range(15)]

        # 2. per-minute spectral entropy over bands (15)
        ent = -(np.nansum(np.where(np.isnan(p_band), 0.0, p_band * np.log(np.maximum(p_band, 1e-300))), axis=2)
               / np.log(25.0))
        ent = np.where(np.isfinite(ent), ent, 0.0)
        feats.append(ent)
        names += [f"specent_min_{i}" for i in range(15)]

        # 3. per-minute tonal prominence: max band E / median band E (15)
        prom = np.nanmax(E, axis=2) / np.maximum(np.nanmedian(E, axis=2), 1e-300)
        prom = np.where(np.isfinite(prom), prom, 0.0)
        feats.append(prom)
        names += [f"tonal_min_{i}" for i in range(15)]

        # 4. per-minute peak band share: max band E / minute total (15)
        peak_share = np.nanmax(E, axis=2) / np.maximum(minute_tot, 1e-300)
        peak_share = np.where(np.isfinite(peak_share), peak_share, 0.0)
        feats.append(peak_share)
        names += [f"peakshare_min_{i}" for i in range(15)]

        # 5-6. per-minute spectral centroid and spread (band-index weighted) (15+15)
        idx = np.arange(25.0)
        cent = np.nansum(p_band * idx[None, None, :], axis=2)
        cent = np.where(np.isfinite(cent), cent, 12.0)
        spread = np.sqrt(np.nansum(p_band * (idx[None, None, :] - cent[:, :, None]) ** 2, axis=2))
        spread = np.where(np.isfinite(spread), spread, 0.0)
        feats.append(cent)
        names += [f"centroid_min_{i}" for i in range(15)]
        feats.append(spread)
        names += [f"spread_min_{i}" for i in range(15)]

        # 7. per-minute level-invariant band ratios (45)
        low_E = np.nansum(E[:, :, 0:13], axis=2)
        mid_E = np.nansum(E[:, :, 13:19], axis=2)
        high_E = np.nansum(E[:, :, 19:25], axis=2)
        feats.append(mid_E / np.maximum(high_E, 1e-300))
        names += [f"mid_high_min_{i}" for i in range(15)]
        feats.append(low_E / np.maximum(mid_E, 1e-300))
        names += [f"low_mid_min_{i}" for i in range(15)]
        feats.append(low_E / np.maximum(high_E, 1e-300))
        names += [f"low_high_min_{i}" for i in range(15)]

        # 8. per-band robust temporal statistics across the 15 minutes (75)
        med = np.nanmedian(W, axis=1)                       # (n,25)
        q25 = np.nanpercentile(W, 25, axis=1)
        q75 = np.nanpercentile(W, 75, axis=1)
        mad = np.nanmedian(np.abs(W - med[:, None, :]), axis=1)
        feats.append(np.where(np.isfinite(med), med, 0.0))
        names += [f"band_med_{i}" for i in range(25)]
        feats.append(np.where(np.isfinite(q75 - q25), q75 - q25, 0.0))
        names += [f"band_iqr_{i}" for i in range(25)]
        feats.append(np.where(np.isfinite(mad), mad, 0.0))
        names += [f"band_mad_{i}" for i in range(25)]

    X_new = np.concatenate(feats, axis=1).astype(np.float32)
    X = np.concatenate([X2, X_new], axis=1).astype(np.float32)
    return X, names2 + names


if __name__ == "__main__":
    d = np.load("work/windows_all.npz")
    X, names = featurize_v3(d["W"][:2000])
    print("shape", X.shape, "n_features", len(names), "base", N_BASE2)
    print("new features:", len(names) - N_BASE2)
    print("finite frac:", float(np.isfinite(X).mean()))
    assert X.shape[1] == len(names) and X.shape[1] > N_BASE2
    print("ok")
