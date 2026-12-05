"""Content fingerprinting used to find clips that share the same underlying audio.

Byte hashes miss re-encoded / re-normalised / re-trimmed copies. This builds a
Haitsma-Kalker style 32-bit sub-fingerprint per frame (sign of band-energy
differences across frequency and time), which ignores gain changes.

Validated during the dataset audit: modified copies (trim + gain + noise +
resample) scored BER 0.06-0.24; unrelated clips scored 0.42-0.44.
"""
from collections import defaultdict

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

SR, NFFT, HOP = 8000, 2048, 64
BER_MAX = 0.30
MIN_OVERLAP_S = 0.30
_edges = np.geomspace(250, 3500, 34)
_freqs = np.fft.rfftfreq(NFFT, 1 / SR)
_bands = [(_freqs >= _edges[i]) & (_freqs < _edges[i + 1]) for i in range(33)]
_weights = 1 << np.arange(32, dtype=np.uint64)


def fingerprint_file(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    g = np.gcd(int(sr), SR)
    x = resample_poly(x, SR // g, int(sr) // g)
    if len(x) < NFFT:
        x = np.pad(x, (0, NFFT - len(x)))
    _, _, Z = stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    E = np.log(np.stack([(np.abs(Z) ** 2)[b].sum(axis=0) for b in _bands], axis=1) + 1e-12)
    D = E[:, :-1] - E[:, 1:]
    bits = (D[1:] - D[:-1]) > 0
    fp = (bits.astype(np.uint64) * _weights).sum(axis=1).astype(np.uint64)
    energy = E[1:].max(axis=1)
    active = energy > (energy.max() - np.log(1e3))
    return bits, fp, active


def _ber(ba, bb, off):
    s, e = max(0, off), min(len(ba), len(bb) + off)
    if e - s <= 0:
        return 1.0, 0
    return float(np.mean(ba[s:e] != bb[s - off:e - off])), e - s


def find_shared_audio(paths, min_hits=2, common_max=150):
    """Return list of (i, j, ber, overlap_s) for index pairs that share audio."""
    fps = [fingerprint_file(p) for p in paths]
    index = defaultdict(list)
    for fi, (_, f, a) in enumerate(fps):
        for t in np.nonzero(a)[0]:
            index[int(f[t])].append((fi, int(t)))
    offsets = defaultdict(lambda: defaultdict(int))
    for lst in index.values():
        if len(lst) < 2 or len(lst) > common_max:
            continue
        for i in range(len(lst)):
            fa, ta = lst[i]
            for j in range(i + 1, len(lst)):
                fb, tb = lst[j]
                if fa != fb:
                    key, off = ((fa, fb), ta - tb) if fa < fb else ((fb, fa), tb - ta)
                    offsets[key][off] += 1
    out = []
    min_frames = int(MIN_OVERLAP_S * SR / HOP)
    for (a, b), offs in offsets.items():
        off, hits = max(offs.items(), key=lambda kv: kv[1])
        if hits < min_hits:
            continue
        ber, n = min((_ber(fps[a][0], fps[b][0], off + d) for d in (-1, 0, 1)), key=lambda t: t[0])
        if n >= min_frames and ber <= BER_MAX:
            out.append((a, b, ber, n * HOP / SR))
    return out


def connected_groups(n, pairs):
    """Union-find over shared-audio pairs -> group id per item."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, *_ in pairs:
        parent[find(a)] = find(b)
    return [find(i) for i in range(n)]
