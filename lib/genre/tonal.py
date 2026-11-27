"""Tonal / ambience / kick-presence features per bar (wip12, T5c), motivated by the user's label review (docs/handoff_genre.md section 3.3):
Liquid Riddim = melodic pads, ambience/space, warm synth, soft hats; no-drum pop tracks; kick presence for 4x4 vs 2-step vs drumless.
Per bar (from the stored bar grid, one STFT of the mono mix), then summarised over regions: intro (first 8 bars), drop (loudest 25 %), later (second half of the track), all.
  chroma_peak   : 1 - normalised entropy of the 12-bin chroma (65-2100 Hz): tonal/harmonic clarity (melody, pads) vs noise/percussive
  chroma_stab   : cosine similarity of the chroma to the previous bar: held pads/chords vs changing riff
  pad           : 1 - mean positive spectral flux of 200-2000 Hz relative to its level: sustained (pad-like) vs hit-like mid content
  gap_db        : 10th percentile / 90th percentile of frame energy 200-8000 Hz in the bar, in dB: space/ambience between hits (more negative = silent gaps, near 0 = filled/reverb tail)
  kick          : mean 40-120 Hz energy on beat frames vs between-beat frames, in dB (kick presence/contrast; near 0 = no kick pattern)
  warm          : 10*log10(energy 200-1500 Hz / energy 4000-16000 Hz): warm vs bright
Plus tonal_global: fraction of bars with chroma_peak above 0.35 (how much of the track is melodic) and index of the first such bar / n_bars (melody entering late)."""

import numpy as np
from lib.genre.texture import _stft_power, _band, N_FFT, HOP

REGIONS = ("intro", "drop", "later", "all")
NAMES = ("chroma_peak", "chroma_stab", "pad", "gap_db", "kick", "warm")


def _empty():
    features = {"tn_%s_%s" % (region, name): np.nan for region in REGIONS for name in NAMES}
    features.update({"tn_melodic_share": np.nan, "tn_melody_entry": np.nan})
    return features


def tonal_features(stereo, rate, bars, stft=None):
    features = _empty()
    bars = np.asarray(bars, np.float64)
    mono = ((stereo[0] + stereo[1]) / 2).astype(np.float32)  # stft = (power, freqs) shared with texture_features, else computed here
    if len(bars) < 12 or len(mono) < N_FFT * 4:
        return features
    power, freqs = stft if stft is not None else _stft_power(mono, rate)
    frame_times = (np.arange(len(power)) * HOP + N_FFT / 2) / rate
    chroma_bins = np.where((freqs >= 65) & (freqs < 2100))[0]
    pitch_class = np.round(12 * np.log2(freqs[chroma_bins] / 440.0) + 69).astype(int) % 12
    chroma = np.zeros((len(power), 12), np.float32)
    for pc in range(12):
        chroma[:, pc] = power[:, chroma_bins[pitch_class == pc]].sum(1)
    mid = _band(power, freqs, 200, 2000)
    gapband = _band(power, freqs, 200, 8000)
    low = _band(power, freqs, 40, 120)
    bright = _band(power, freqs, 4000, 16000)
    warm_band = _band(power, freqs, 200, 1500)
    flux_mid = np.maximum(np.diff(np.sqrt(mid), prepend=0), 0)
    n_bars = len(bars) - 1
    per = {name: np.full(n_bars, np.nan) for name in NAMES}
    energy = np.full(n_bars, -np.inf)
    previous = None
    for bar in range(n_bars):
        a, b = np.searchsorted(frame_times, [bars[bar], bars[bar + 1]])
        if b - a < 16:
            previous = None
            continue
        energy[bar] = np.log(power[a:b].sum() + 1e-12)
        c = chroma[a:b].sum(0) + 1e-12
        c = c / c.sum()
        per["chroma_peak"][bar] = 1 - (-(c * np.log(c)).sum() / np.log(12))
        if previous is not None:
            per["chroma_stab"][bar] = float(np.dot(c, previous) / (np.linalg.norm(c) * np.linalg.norm(previous)))
        previous = c
        per["pad"][bar] = 1 - np.clip(flux_mid[a:b].mean() / (np.sqrt(mid[a:b]).mean() + 1e-12), 0, 1)
        g = gapband[a:b]
        per["gap_db"][bar] = max(-60.0, 10 * np.log10((np.percentile(g, 10) + 1e-12) / (np.percentile(g, 90) + 1e-12)))
        beat_time = bars[bar] + (bars[bar + 1] - bars[bar]) * np.arange(4) / 4
        beat_frame = np.searchsorted(frame_times, beat_time) - a
        on = np.zeros(b - a, bool)
        for f in beat_frame:
            if 0 <= f < b - a:
                on[max(0, f - 1) : f + 2] = True
        if on.any() and (~on).any():
            per["kick"][bar] = 10 * np.log10((low[a:b][on].mean() + 1e-12) / (low[a:b][~on].mean() + 1e-12))
        per["warm"][bar] = 10 * np.log10((warm_band[a:b].mean() + 1e-12) / (bright[a:b].mean() + 1e-12))
    valid = np.isfinite(energy)
    if valid.sum() < 12:
        return features
    order = np.argsort(np.where(valid, energy, -np.inf))[::-1]
    regions = {"intro": np.arange(0, min(8, n_bars)), "drop": order[: max(4, int(valid.sum() * 0.25))], "later": np.arange(n_bars // 2, n_bars), "all": np.arange(n_bars)}
    for region, idx in regions.items():
        for name in NAMES:
            values = per[name][idx]
            values = values[np.isfinite(values)]
            features["tn_%s_%s" % (region, name)] = float(np.median(values)) if len(values) else np.nan
    peak = per["chroma_peak"][valid]
    melodic = peak > 0.35
    features["tn_melodic_share"] = float(melodic.mean())
    features["tn_melody_entry"] = float(np.argmax(melodic) / len(melodic)) if melodic.any() else 1.0
    return features
