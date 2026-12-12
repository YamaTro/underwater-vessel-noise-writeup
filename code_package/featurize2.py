"""V11 feature set (2026-12-02): featurize() base 520 + ~130 new features.

Why: Neon advice for the next phase — seed expansion closed at V10a, focus
moves to features/representation. The base set has no per-band spectral-shape
features (band energy shares, adjacent-band differences, per-band peakiness)
and no minute-energy concentration features, although the SA-proxy vs real
vessel difference is exactly spectral shape (SA proxy low-freq fraction
~0.99 vs VTUAD ~0.58-0.64). All new features are NaN-safe (nanmean/nansum)
and computed from the same 15x25 dB window.

featurize.py is left untouched: old models depend on its exact 520 columns.
featurize_v2 returns (X, names) with 520 + N_NEW columns; new models train
on it, old models keep using featurize().
"""
import numpy as np
from featurize import featurize, BANDS_HZ

N_BASE = 520


def featurize_v2(W):
    X0, names0 = featurize(W)
    W = np.asarray(W, dtype=np.float64)
    n = len(W)
    E = 10.0 ** (W / 10.0)
    feats, names = [], []

    with np.errstate(invalid="ignore"):
        band_mean = np.nanmean(W, axis=1)          # (n,25)
        band_max = np.nanmax(W, axis=1)
        band_min = np.nanmin(W, axis=1)
        band_mean_lin = np.nanmean(E, axis=1)
    minute_tot = np.nansum(E, axis=2)              # (n,15)
    minute_db = 10 * np.log10(np.maximum(minute_tot, 1e-300))
    tot_E = minute_tot.sum(axis=1)

    # 1. per-band linear-energy share of total (25)
    band_E = np.nansum(E, axis=1)                  # (n,25)
    feats.append(band_E / np.maximum(tot_E[:, None], 1e-300))
    names += [f"band_share_{i}" for i in range(25)]

    # 2. adjacent-band spectral shape: band_mean differences (24)
    feats.append(np.diff(band_mean, axis=1))
    names += [f"band_diff_{i}" for i in range(24)]

    # 3. per-band peakiness and range (25 + 25)
    feats.append(band_max - band_mean)
    names += [f"band_peak_{i}" for i in range(25)]
    feats.append(band_max - band_min)
    names += [f"band_range_{i}" for i in range(25)]

    # 4. per-band temporal trend across the 15 minutes (25)
    x = np.arange(15.0)
    xc = x - x.mean()
    denom = (xc ** 2).sum()
    band_slope = ((W - np.nanmean(W, axis=1, keepdims=True)) * xc[None, :, None]).sum(axis=1) / denom
    # NaN-safe: rows with NaN give NaN slopes; replace NaN slope with 0 (no trend info)
    band_slope = np.where(np.isnan(band_slope), 0.0, band_slope)
    feats.append(band_slope)
    names += [f"band_tslope_{i}" for i in range(25)]

    # 5. minute-energy concentration (6)
    m_sorted = np.sort(minute_tot, axis=1)[:, ::-1]          # descending
    top1 = m_sorted[:, 0] / np.maximum(tot_E, 1e-300)
    top3 = m_sorted[:, :3].sum(axis=1) / np.maximum(tot_E, 1e-300)
    p = minute_tot / np.maximum(tot_E[:, None], 1e-300)
    entropy = -(p * np.log(np.maximum(p, 1e-300))).sum(axis=1) / np.log(15.0)
    conc = np.stack([top1, top3, entropy,
                     minute_db.max(axis=1) - minute_db.min(axis=1),
                     minute_db.std(axis=1),
                     (minute_tot > minute_tot.mean(axis=1, keepdims=True)).sum(axis=1) / 15.0], axis=1)
    feats.append(conc)
    names += ["min_top1_share", "min_top3_share", "min_entropy",
              "min_db_range", "min_db_std", "min_above_mean_frac"]

    # 6. per-minute mid/high energy fractions (30)
    mid_E = np.nansum(E[:, :, 13:19], axis=2)
    high_E = np.nansum(E[:, :, 19:25], axis=2)
    feats.append(mid_E / np.maximum(minute_tot, 1e-300))
    names += [f"midfrac_min_{i}" for i in range(15)]
    feats.append(high_E / np.maximum(minute_tot, 1e-300))
    names += [f"highfrac_min_{i}" for i in range(15)]

    # 7. per-minute spectral slope (15): dB vs log-frequency trend within a minute
    lf = np.log10(BANDS_HZ)
    lfc = lf - lf.mean()
    lden = (lfc ** 2).sum()
    min_slope = ((W - np.nanmean(W, axis=2, keepdims=True)) * lfc[None, None, :]).sum(axis=2) / lden
    min_slope = np.where(np.isnan(min_slope), 0.0, min_slope)
    feats.append(min_slope)
    names += [f"specslope_min_{i}" for i in range(15)]

    X_new = np.concatenate(feats, axis=1).astype(np.float32)
    X = np.concatenate([X0, X_new], axis=1).astype(np.float32)
    return X, names0 + names


if __name__ == "__main__":
    d = np.load("work/windows_all.npz")
    X, names = featurize_v2(d["W"][:2000])
    print("shape", X.shape, "n_features", len(names), "base", N_BASE)
    print("new features:", len(names) - N_BASE)
    print("finite frac:", float(np.isfinite(X).mean()))
    # sanity: new-feature block must be finite for most rows
    assert X.shape[1] == len(names) and X.shape[1] > N_BASE
    print("ok")
