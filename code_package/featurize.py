"""Shared feature engineering for 15x25 dB windows (NaN allowed).

Input: W float array (N,15,25) of band levels in dB.
Output: float32 feature matrix (N, F) with column names.
"""
import numpy as np

BANDS_HZ = 10.0 ** (1.5 + 0.1 * np.arange(25))  # 31.6 .. 7943.3


def featurize(W):
    W = np.asarray(W, dtype=np.float64)
    n = len(W)
    E = 10.0 ** (W / 10.0)                       # linear energy, NaN propagates
    feats = [W.reshape(n, -1)]                   # raw 375 dB values
    names = [f"raw_{i}" for i in range(375)]

    with np.errstate(invalid="ignore"):
        band_mean = np.nanmean(W, axis=1)        # (n,25)
        band_max = np.nanmax(W, axis=1)
        band_std = np.nanstd(W, axis=1)
        band_mean_lin = np.nanmean(E, axis=1)
    feats += [band_mean, band_max, band_std, 10 * np.log10(band_mean_lin)]
    names += ([f"band_mean_{i}" for i in range(25)] + [f"band_max_{i}" for i in range(25)]
              + [f"band_std_{i}" for i in range(25)] + [f"band_meanlin_{i}" for i in range(25)])

    minute_tot = np.nansum(E, axis=2)            # (n,15)
    minute_db = 10 * np.log10(np.maximum(minute_tot, 1e-300))
    low_E = np.nansum(E[:, :, :13], axis=2)
    low_frac_min = low_E / np.maximum(minute_tot, 1e-300)
    feats += [minute_db, low_frac_min]
    names += [f"minute_db_{i}" for i in range(15)] + [f"lowfrac_min_{i}" for i in range(15)]

    tot_E = minute_tot.sum(axis=1)
    g = {}
    g["total_db"] = 10 * np.log10(np.maximum(tot_E, 1e-300))
    for nm, sl in [("low", slice(0, 13)), ("mid", slice(13, 19)), ("high", slice(19, 25))]:
        g[f"frac_{nm}"] = np.nansum(E[:, :, sl], axis=(1, 2)) / np.maximum(tot_E, 1e-300)
    mt_mean = minute_tot.mean(axis=1)
    g["peak_ratio"] = minute_tot.max(axis=1) / np.maximum(mt_mean, 1e-300)
    g["minute_cv"] = minute_tot.std(axis=1) / np.maximum(mt_mean, 1e-300)
    x = np.arange(15.0)
    slope = ((minute_db - minute_db.mean(axis=1, keepdims=True)) * (x - 7)).sum(axis=1) / ((x - 7) ** 2).sum()
    g["minute_slope"] = slope
    g["first5_last5"] = minute_db[:, :5].mean(axis=1) - minute_db[:, 10:].mean(axis=1)
    g["argmax_minute"] = minute_tot.argmax(axis=1) / 14.0
    g["lowfrac_mean"] = low_frac_min.mean(axis=1)
    g["lowfrac_max"] = low_frac_min.max(axis=1)
    g["lowfrac_std"] = low_frac_min.std(axis=1)
    lf = np.log10(BANDS_HZ)
    spec_slope = ((band_mean - band_mean.mean(axis=1, keepdims=True)) * (lf - lf.mean())).sum(axis=1) / ((lf - lf.mean()) ** 2).sum()
    g["spec_slope"] = spec_slope
    g["spec_range"] = band_mean.max(axis=1) - band_mean.min(axis=1)
    g["nan_frac"] = np.isnan(W).reshape(n, -1).mean(axis=1)
    feats.append(np.stack([g[k] for k in g], axis=1))
    names += list(g.keys())

    X = np.concatenate(feats, axis=1).astype(np.float32)
    return X, names
