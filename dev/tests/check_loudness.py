"""Sanity check of lib/genre/loudness.py against BS.1770 reference values (synthetic sines and a step signal). Run: python dev/tests/check_loudness.py"""

import _bootstrap
import numpy as np
from lib.genre import loudness as L
from lib.genre import loudness as L

sr = 48000
# 1) K-weighting coefficients vs the standard's 48 kHz table
sos = L.k_weighting_sos(48000)
print("shelf b", sos[0][:3], "a", sos[0][4:])
# 2) full-scale 997 Hz sine: one channel -3.01 LUFS, both channels 0.0 LUFS
t = np.arange(sr * 20) / sr
s = np.sin(2 * np.pi * 997 * t).astype(np.float32)
st = np.stack([s, s])
c = np.concatenate([[0], np.cumsum(L.weighted_power(st, sr))])
i, r = L.integrated_and_range(c, sr)
print("integrated full-scale sine stereo:", round(i, 2), "(expect 0.0)  range", round(r, 2))
# 3) mono decode correction
mono = s[None, :]
f, _ = L.loudness_profile(mono, sr, [0.0, 500.0, 1000.0, 1500.0], 0, mono_decode=True)
# 4) step signal: bars at 150 bpm (bar 1.6 s), 16 bars quiet (-30 dB), 16 bars loud (-6 dB)
bpm = 150
period = 60 / bpm
bar = 4 * period
n_bars = 40
grid = [1000 * period * k for k in range(n_bars * 4)]
amp = np.concatenate([np.full(int(16 * bar * sr), 10 ** (-30 / 20)), np.full(int(24 * bar * sr), 10 ** (-6 / 20))])
n = len(amp)
x = (np.sin(2 * np.pi * 997 * np.arange(n) / sr) * amp).astype(np.float32)
st = np.stack([x, x])
feat, bars = L.loudness_profile(st, sr, grid, 0)
print("bars", len(bars), "bar0", round(bars[0], 2), "bar30", round(bars[30], 2), "(expect -30 and -6)")
for k in ("intro_lufs", "loudest_block_lufs", "loudest_block_position", "loudest_minus_intro", "buildup_lufs", "crest_db", "lufs_integrated"):
    print(k, round(feat[k], 2))
print("feature count", len(feat), "names ok", set(L.PROFILE_NAMES) <= set(feat))
# short track fallback
f2, b2 = L.loudness_profile(st[:, : sr * 5], sr, grid, 0)
print("short track keys", len(f2))
import time

t0 = time.time()
big = np.random.randn(2, sr * 240).astype(np.float32) * 0.1
L.loudness_profile(big, sr, [1000 * period * k for k in range(600)], 0)
print("240 s stereo profile took", round(time.time() - t0, 2), "s")
one = np.stack([s, np.zeros_like(s)])
c = np.concatenate([[0], np.cumsum(L.weighted_power(one, sr))])
print("one channel sine:", round(L.integrated_and_range(c, sr)[0], 2), "(expect -3.01)")
