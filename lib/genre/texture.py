"""Texture / modulation features per bar (docs/handoff_genre.md section 5.3): aimed at Riddim vs Tearout vs Liquid Riddim.
Everything is computed per bar of the stored grid from one STFT of the mono mix and then summarised over region sets:
  intro = first 8 bars, drop = the loudest 25 % of bars (by frame energy), buildup = the 8 bars before the loudest bar.
Per-bar measures: spectral flatness 1-10 kHz (noisiness/distortion), high-band share (> 2 kHz), sub share (< 150 Hz), centroid, crest factor, stereo width, onset (flux) density.
Modulation: amplitude envelope of the low (30-250 Hz) and mid (250-2000 Hz) bands, resampled to 128 points per bar, magnitude spectrum at 1..16 cycles per bar, averaged over drop bars
and normalised to sum 1 (tempo independent wobble/rhythm fingerprint: riddim = slow wobble, tearout = fast/irregular)."""

import numpy as np

REGIONS = ("intro", "drop", "buildup")
MOD_CYCLES = 16
BAR_POINTS = 128
N_FFT, HOP = 2048, 1024


def _stft_power(mono, rate):
    """Power spectrogram (frames, N_FFT//2+1) float32. scipy's FFT on a strided view in chunks: same numbers as the old fancy-indexing version up to float32 rounding,
    but faster and with a small peak memory (matters when several workers run)."""
    from scipy.fft import rfft

    window = np.hanning(N_FFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(mono, N_FFT)[::HOP]
    spectrum = np.empty((len(frames), N_FFT // 2 + 1), np.float32)
    for start in range(0, len(frames), 1024):
        chunk = rfft(frames[start : start + 1024] * window, axis=1)
        spectrum[start : start + 1024] = chunk.real**2 + chunk.imag**2
    return spectrum, np.fft.rfftfreq(N_FFT, 1.0 / rate)


def mono_mix(stereo):
    return ((stereo[0] + stereo[1]) / 2).astype(np.float32)


def _band(spectrum, freqs, low, high):
    return spectrum[:, (freqs >= low) & (freqs < high)].sum(1)


def texture_features(stereo, rate, bars, stft=None):
    """stereo (2, n) float32, bars = bar start times in seconds (last entry = end of last bar). Returns dict of 'tx_*' floats (NaN when too short).
    stft = (power, freqs) already computed by the caller (features.py shares ONE spectrogram between texture and tonal), else computed here."""
    mono = mono_mix(stereo)
    side = ((stereo[0] - stereo[1]) / 2).astype(np.float32)
    bars = np.asarray(bars, np.float64)
    names = ["flat", "high", "sub", "centroid", "crest", "width", "flux"]
    features = {"tx_%s_%s_%s" % (region, name, stat): np.nan for region in REGIONS for name in names for stat in ("mean",)}
    for band in ("low", "mid"):
        for cycle in range(1, MOD_CYCLES + 1):
            features["tx_mod_%s_%d" % (band, cycle)] = np.nan
    features["tx_mod_low_entropy"] = features["tx_mod_mid_entropy"] = np.nan
    if len(bars) < 12 or len(mono) < N_FFT * 4:
        return features
    power, freqs = stft if stft is not None else _stft_power(mono, rate)
    frame_times = (np.arange(len(power)) * HOP + N_FFT / 2) / rate
    total = power.sum(1) + 1e-12
    flat_bins = (freqs >= 1000) & (freqs < 10000)
    flatness = np.exp(np.log(power[:, flat_bins] + 1e-12).mean(1)) / (power[:, flat_bins].mean(1) + 1e-12)
    high = _band(power, freqs, 2000, 24000) / total
    sub = _band(power, freqs, 30, 150) / total
    centroid = (power * freqs[None, :]).sum(1) / total
    low_env = np.sqrt(_band(power, freqs, 30, 250))
    mid_env = np.sqrt(_band(power, freqs, 250, 2000))
    flux = np.maximum(np.diff(np.log(power[:, (freqs >= 30) & (freqs < 8000)].sum(1) + 1e-12), prepend=0), 0)
    n_bars = len(bars) - 1
    per_bar = {k: np.full(n_bars, np.nan) for k in names}
    mod = {"low": [], "mid": []}
    energy = np.full(n_bars, -np.inf)
    for bar in range(n_bars):
        a, b = np.searchsorted(frame_times, [bars[bar], bars[bar + 1]])
        if b - a < 8:
            mod["low"].append(None)
            mod["mid"].append(None)
            continue
        s0, s1 = int(bars[bar] * rate), int(bars[bar + 1] * rate)
        segment = mono[s0:s1]
        energy[bar] = np.log(total[a:b].mean())
        per_bar["flat"][bar] = flatness[a:b].mean()
        per_bar["high"][bar] = high[a:b].mean()
        per_bar["sub"][bar] = sub[a:b].mean()
        per_bar["centroid"][bar] = centroid[a:b].mean()
        per_bar["crest"][bar] = 20 * np.log10((np.abs(segment).max() + 1e-9) / (np.sqrt(np.mean(segment**2)) + 1e-9))
        per_bar["width"][bar] = 10 * np.log10((np.mean(side[s0:s1] ** 2) + 1e-12) / (np.mean(segment**2) + 1e-12))
        per_bar["flux"][bar] = flux[a:b].mean()
        grid = np.linspace(frame_times[a], frame_times[b - 1], BAR_POINTS, endpoint=False)
        for key, env in (("low", low_env), ("mid", mid_env)):
            resampled = np.interp(grid, frame_times[a:b], env[a:b])
            resampled = resampled - resampled.mean()
            mod[key].append(np.abs(np.fft.rfft(resampled))[1 : MOD_CYCLES + 1] / (np.abs(resampled).sum() + 1e-9))
    valid = np.isfinite(energy)
    if valid.sum() < 12:
        return features
    loudest = int(np.argmax(energy))
    order = np.argsort(np.where(valid, energy, -np.inf))[::-1]
    regions = {"intro": np.arange(0, min(8, n_bars)), "drop": order[: max(4, int(valid.sum() * 0.25))], "buildup": np.arange(max(0, loudest - 8), loudest)}
    for region, idx in regions.items():
        for name in names:
            values = per_bar[name][idx]
            values = values[np.isfinite(values)]
            features["tx_%s_%s_mean" % (region, name)] = float(values.mean()) if len(values) else np.nan
    for key in ("low", "mid"):
        rows = [mod[key][i] for i in regions["drop"] if mod[key][i] is not None]
        if not rows:
            continue
        spectrum = np.mean(rows, 0)
        spectrum = spectrum / (spectrum.sum() + 1e-12)
        for cycle in range(MOD_CYCLES):
            features["tx_mod_%s_%d" % (key, cycle + 1)] = float(spectrum[cycle])
        features["tx_mod_%s_entropy" % key] = float(-(spectrum * np.log(spectrum + 1e-12)).sum())
    return features
