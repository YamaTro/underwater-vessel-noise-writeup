"""VTUAD WAV -> 1-minute third-octave band summaries (smoke test).

Converts 32 kHz WAV clips to per-minute TOL levels on the SAME 25-band
deci-decade grid as the SA data (centres 10**(1.5+0.1*i) Hz, 31.6..7943 Hz).
Method: 1 s Hann frames, 50% overlap, averaged periodogram per minute,
integrate PSD over each 1/3-octave band, 10*log10(band power).

Absolute calibration is UNKNOWN (WAV int16 scale, no hydrophone sensitivity),
so levels are relative dB. That is sufficient for use as the vessel component
V in mixture = B + alpha*V, because alpha rescales total energy to the target
share; what matters is the per-band shape and the minute-to-minute trajectory.
Do NOT compare absolute dB values against the SA data, only shapes/ratios.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

BANDS_HZ = 10.0 ** (1.5 + 0.1 * np.arange(25))
EDGES_LO = BANDS_HZ * 10 ** (-0.05)
EDGES_HI = BANDS_HZ * 10 ** (0.05)


def minute_tol(x, fs):
    """x: float array, exactly 60 s at fs. Returns (25,) relative dB levels."""
    frame = fs  # 1 s
    hop = frame // 2
    win = np.hanning(frame)
    win_pow = (win ** 2).sum()
    n_frames = (len(x) - frame) // hop + 1
    # accumulate periodograms
    psd_sum = None
    freqs = np.fft.rfftfreq(frame, 1 / fs)
    for i in range(n_frames):
        seg = x[i * hop:i * hop + frame] * win
        spec = np.fft.rfft(seg)
        psd = (np.abs(spec) ** 2) / (win_pow * fs)  # per-Hz, one-sided x2 below
        psd[1:-1] *= 2.0
        psd_sum = psd if psd_sum is None else psd_sum + psd
    psd_mean = psd_sum / n_frames
    df = freqs[1] - freqs[0]
    out = np.empty(25)
    for b in range(25):
        m = (freqs >= EDGES_LO[b]) & (freqs < EDGES_HI[b])
        out[b] = 10 * np.log10(max(psd_mean[m].sum() * df, 1e-300))
    return out


def process_wav_bytes(data, clip_id):
    fs, wav = wavfile.read(__import__("io").BytesIO(data))
    assert fs == 32000, f"{clip_id}: fs={fs}"
    x = wav.astype(np.float64)
    if x.ndim > 1:
        x = x[:, 0]
    # scale to [-1, 1] by dtype (int16 -> 32768, int32 -> 2**31); scale cancels
    # in relative band levels but keep it correct anyway
    x = x / (32768.0 if wav.dtype == np.int16 else 2147483648.0 if wav.dtype == np.int32 else 1.0)
    n_min = len(x) // (60 * fs)
    rows = []
    for m in range(n_min):
        seg = x[m * 60 * fs:(m + 1) * 60 * fs]
        rows.append(minute_tol(seg, fs))
    return np.array(rows), n_min


def main(zip_path, out_path):
    minutes, meta = [], []
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".wav"))
        print(f"{len(names)} wav files in {zip_path}")
        for name in names:
            clip_id = Path(name).stem
            rows, n_min = process_wav_bytes(z.read(name), clip_id)
            print(f"{name}: {n_min} full minutes, "
                  f"band-mean dB range [{rows.mean(axis=1).min():.1f}, {rows.mean(axis=1).max():.1f}]",
                  flush=True)
            minutes.append(rows)
            meta += [(clip_id, m) for m in range(n_min)]
    M = np.vstack(minutes)
    np.savez_compressed(out_path, tol=M, meta=np.array(meta))
    print(f"saved {out_path}: {M.shape} (minutes x 25 bands)")
    # sanity: low-frequency fraction (<=501.2 Hz, bands 0..12) per minute
    E = 10.0 ** (M / 10.0)
    lowfrac = E[:, :13].sum(axis=1) / E.sum(axis=1)
    print(f"lowfrac (<=501 Hz): mean {lowfrac.mean():.3f} median {np.median(lowfrac):.3f} "
          f"p10 {np.quantile(lowfrac, 0.1):.3f} p90 {np.quantile(lowfrac, 0.9):.3f}")
    print(f"band-mean profile (dB, relative): {np.round(M.mean(axis=0), 1)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
