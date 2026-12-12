"""Build 15-minute windows (15 x 25 bands, dB) from the per-site parquet corpus.

Filters: dur >= 55 s and all 25 common bands finite. Windows are 15 consecutive
minutes (t step exactly 60 s) within one recorder, non-overlapping.
Outputs work/windows_all.npz with arrays:
  W        float32 (N,15,25) dB windows
  site     int16   site id
  block    int32   time-block id (site-wise 5 chronological blocks) for split
  vessel   float32 vesselness score (low-freq dominance * peakiness)
"""
import glob
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BANDS = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5",
         "199.5", "251.2", "316.2", "398.1", "501.2", "631", "794.3", "1000",
         "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
         "6309.6", "7943.3"]
COLS = ["recorder", "t", "dur"] + [f"TOL_{b}" for b in BANDS]

all_W, all_site, all_block, all_vessel = [], [], [], []
rng = np.random.default_rng(42)

for path in sorted(glob.glob("data/extracted/acoustics/*.parquet")):
    site_id = int(path.split("/")[-1].split("_")[0])
    df = pq.read_table(path, columns=COLS).to_pandas()
    df = df.drop_duplicates(subset=["recorder", "t"])
    df = df.sort_values(["recorder", "t"]).reset_index(drop=True)
    ok = (df["dur"] >= 55) & df[[f"TOL_{b}" for b in BANDS]].notna().all(axis=1)
    df = df[ok]
    X = df[[f"TOL_{b}" for b in BANDS]].to_numpy(dtype=np.float32)
    tsec = (df["t"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()
    rec = df["recorder"].to_numpy()
    # consecutive runs within recorder: step ~60 s (exports jitter by +/-1 s)
    step_ok = np.zeros(len(df), dtype=bool)
    if len(df) > 1:
        d = np.diff(tsec)
        step_ok[1:] = (d >= 58) & (d <= 62) & (rec[1:] == rec[:-1])
    # run-length encoding of consecutive chains
    wins = []
    i = 0
    n = len(df)
    while i < n:
        j = i
        while j + 1 < n and step_ok[j + 1]:
            j += 1
        run_len = j - i + 1
        for s in range(i, j - 14 + 1, 15):
            wins.append(s)
        i = j + 1
    if not wins:
        print(path, "no windows")
        continue
    W = np.stack([X[s:s + 15] for s in wins])
    starts = tsec[np.array(wins)]
    # chronological blocks within site (5 quantile blocks by start time)
    qs = np.quantile(starts, [0.2, 0.4, 0.6, 0.8])
    block = np.digitize(starts, qs).astype(np.int32)
    # vesselness: linear energy, low-band (<=501.2 Hz, bands 0..12) dominance and peakiness
    E = 10.0 ** (W.astype(np.float64) / 10.0)
    minute_tot = E.sum(axis=2)                    # (n,15)
    low_frac = E[:, :, :13].sum(axis=2) / minute_tot
    peak = minute_tot.max(axis=1) / minute_tot.mean(axis=1)
    vessel = (low_frac.mean(axis=1) * np.log(peak)).astype(np.float32)
    all_W.append(W)
    all_site.append(np.full(len(W), site_id, dtype=np.int16))
    all_block.append(block)
    all_vessel.append(vessel)
    print(f"site {site_id}: rows={len(df)} windows={len(W)}")

W = np.concatenate(all_W)
site = np.concatenate(all_site)
block = np.concatenate(all_block)
vessel = np.concatenate(all_vessel)
np.savez_compressed("work/windows_all.npz", W=W, site=site, block=block, vessel=vessel)
print("TOTAL windows:", len(W), "shape:", W.shape)
print("vesselness quantiles:", np.round(np.quantile(vessel, [0, .25, .5, .75, .9, .99, 1]), 3))
