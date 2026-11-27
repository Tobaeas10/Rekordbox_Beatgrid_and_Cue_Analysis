"""Absolute loudness (ITU-R BS.1770 K-weighted LUFS) per bar plus a fixed-length loudness profile for the genre classifier.

Why: BE and the cue features are normalised per song (docs/handoff_genre.md 4.2), so they cannot tell a quiet riddim intro from a loud tearout buildup.
Loudness here is absolute: the audio is decoded without any gain (ffmpeg, float), K-weighted, and measured per bar on the stored beat grid.
Stereo (two channels) gives true BS.1770 values (a full-scale 997 Hz sine on one channel = -3.01 LUFS, on both channels = 0.0 LUFS). A mono decode is accepted as a fallback and corrected by +3.01 dB
(exact for centred material, a slight under-estimate for wide material), flagged in the profile.
Pure numpy/scipy, no extra dependency."""

import subprocess

import numpy as np
from scipy.signal import sosfilt

LUFS_OFFSET = -0.691
MONO_TO_STEREO_DB = 3.010299957
SILENCE_FLOOR_LUFS = -70.0


def k_weighting_sos(sample_rate):
    """BS.1770 pre-filter (high shelf) and RLB high-pass as two biquads for any sample rate (analytic design, matches the 48 kHz table of the standard)."""
    shelf_frequency, shelf_gain_db, shelf_q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * shelf_frequency / sample_rate)
    vh = 10 ** (shelf_gain_db / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / shelf_q + k * k
    shelf = [(vh + vb * k / shelf_q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / shelf_q + k * k) / a0, 1.0, 2 * (k * k - 1) / a0, (1 - k / shelf_q + k * k) / a0]
    high_pass_frequency, high_pass_q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * high_pass_frequency / sample_rate)
    a0 = 1 + k / high_pass_q + k * k
    high_pass = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / high_pass_q + k * k) / a0]
    return np.array([shelf, high_pass])


def decode_stereo(path, sample_rate=48000):
    """Stereo float32 (2, n) through ffmpeg without any gain; mono files are duplicated to both channels (ffmpeg upmix), so a mono file measures like a centred stereo file."""
    from lib import ffmpeg_tools

    raw = subprocess.run([ffmpeg_tools.executable("ffmpeg"), "-v", "error", "-threads", "1", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sample_rate), "-"], capture_output=True, check=True).stdout
    samples = np.frombuffer(raw, dtype=np.float32)
    return samples[: len(samples) // 2 * 2].reshape(-1, 2).T.copy(), sample_rate


def weighted_power(channels, sample_rate):
    """Sum over channels of the squared K-weighted signal, float64, one value per sample (channel weights are 1 for L/R)."""
    channels = np.atleast_2d(channels).astype(np.float64)
    sos = k_weighting_sos(sample_rate)
    if len(channels) > 1:  # wip32c: sequential (was threaded in wip30); the sum order stays L, R
        return sum(sosfilt(sos, channel) ** 2 for channel in channels)
    return sosfilt(sos, channels[0]) ** 2


def lufs_of(mean_square):
    mean_square = np.asarray(mean_square, np.float64)
    return np.where(mean_square > 0, LUFS_OFFSET + 10 * np.log10(np.maximum(mean_square, 1e-30)), -np.inf)


def interval_loudness(cumulative_power, sample_rate, start_seconds, end_seconds):
    """LUFS of each interval [start, end) (arrays of seconds) from the cumulative sum of the weighted power (ungated, like a long momentary block)."""
    last = len(cumulative_power) - 1
    start_index = np.clip(np.rint(np.asarray(start_seconds) * sample_rate).astype(int), 0, last)
    end_index = np.clip(np.rint(np.asarray(end_seconds) * sample_rate).astype(int), 0, last)
    length = np.maximum(end_index - start_index, 1)
    return lufs_of((cumulative_power[end_index] - cumulative_power[start_index]) / length)


def integrated_and_range(cumulative_power, sample_rate):
    """BS.1770 integrated loudness (400 ms blocks, 75% overlap, -70 LUFS absolute gate, -10 LU relative gate) and an EBU R128 style loudness range from 3 s blocks (1 s hop, -20 LU relative gate, P95-P10)."""
    duration = (len(cumulative_power) - 1) / sample_rate
    if duration < 0.4:
        return float("nan"), float("nan")
    starts = np.arange(0, duration - 0.4 + 1e-9, 0.1)
    block = interval_loudness(cumulative_power, sample_rate, starts, starts + 0.4)
    kept = block[block > -70.0]
    if not len(kept):
        return float("-inf"), 0.0
    relative_gate = lufs_of(np.mean(10 ** ((kept - LUFS_OFFSET) / 10))) - 10.0
    gated = block[block > max(-70.0, relative_gate)]
    integrated = float(lufs_of(np.mean(10 ** ((gated - LUFS_OFFSET) / 10)))) if len(gated) else float("-inf")
    loudness_range = 0.0
    if duration >= 3.0:
        short_starts = np.arange(0, duration - 3.0 + 1e-9, 1.0)
        short_term = interval_loudness(cumulative_power, sample_rate, short_starts, short_starts + 3.0)
        short_term = short_term[short_term > -70.0]
        if len(short_term):
            short_gate = lufs_of(np.mean(10 ** ((short_term - LUFS_OFFSET) / 10))) - 20.0
            short_term = short_term[short_term > short_gate]
            if len(short_term) > 1:
                loudness_range = float(np.percentile(short_term, 95) - np.percentile(short_term, 10))
    return integrated, loudness_range


def bar_boundaries(grid_times_ms, first_downbeat_index, duration_seconds):
    """Start times (s) of every complete bar from the stored grid's first downbeat on, plus the end of the last one. Constant tempo assumed (as in lib/cues/cue_predictor.bar_ms)."""
    period_ms = (grid_times_ms[-1] - grid_times_ms[0]) / (len(grid_times_ms) - 1)
    first_seconds = (grid_times_ms[0] + first_downbeat_index * period_ms) / 1000.0
    bar_seconds = 4 * period_ms / 1000.0
    bar_count = int((duration_seconds - first_seconds) / bar_seconds)
    return first_seconds + bar_seconds * np.arange(bar_count + 1), bar_seconds


PROFILE_BLOCK_COUNT = 8  # first 8 four-bar blocks = first 32 bars (intro) as raw series
PROFILE_RESAMPLED_POINTS = 16  # 4-bar block series resampled to a fixed number of points over the whole track
LOUDNESS_FLOOR_LUFS = -60.0  # values below (silence) are clamped so features stay finite


def _clamp(values):
    return np.maximum(np.nan_to_num(np.asarray(values, np.float64), nan=LOUDNESS_FLOOR_LUFS, neginf=LOUDNESS_FLOOR_LUFS), LOUDNESS_FLOOR_LUFS)


def bar_boundaries_from_beats(beats, duration_seconds):
    """Bar starts (s) from the stored grid itself (beats with beat_in_bar == 1), so tempo changes are followed. Last boundary = last downbeat + median bar length if it fits in the audio."""
    starts = np.array([beat[2] for beat in beats if beat[0] == 1], np.float64) / 1000.0
    if len(starts) < 2:
        return np.array([])
    end = starts[-1] + float(np.median(np.diff(starts)))
    return np.concatenate([starts, [end]]) if end <= duration_seconds else starts


def loudness_profile(channels, sample_rate, grid_times_ms, first_downbeat_index, mono_decode=False, bars=None):
    """Returns (feature dict name -> float, bar_lufs array). Feature names are stable (they are the column names in the training bundle). `bars` = explicit bar boundaries in seconds (tempo changes), else derived from a constant grid."""
    channels = np.atleast_2d(channels)
    duration = channels.shape[1] / sample_rate
    power = weighted_power(channels, sample_rate)
    cumulative = np.concatenate([[0.0], np.cumsum(power)])
    correction = MONO_TO_STEREO_DB if (mono_decode and channels.shape[0] == 1) else 0.0
    integrated, loudness_range = integrated_and_range(cumulative, sample_rate)
    if bars is None:
        bars, _ = bar_boundaries(grid_times_ms, first_downbeat_index, duration)
    bar_lufs = _clamp(interval_loudness(cumulative, sample_rate, bars[:-1], bars[1:]) + correction) if len(bars) > 1 else np.array([])
    features = {"lufs_integrated": float(_clamp(integrated + correction)), "lufs_range": float(loudness_range), "bars": float(len(bar_lufs))}
    peak_db = 20 * np.log10(max(float(np.max(np.abs(channels))), 1e-9))
    features["peak_db"] = float(peak_db)
    features["crest_db"] = float(peak_db - features["lufs_integrated"])
    if len(bar_lufs) < 8:
        for name in PROFILE_NAMES:
            features.setdefault(name, float("nan"))
        return features, bar_lufs
    for percentile in (10, 50, 90):
        features["bar_lufs_p%d" % percentile] = float(np.percentile(bar_lufs, percentile))
    block_count = len(bar_lufs) // 4
    blocks = _clamp(lufs_of(np.array([np.mean(10 ** ((bar_lufs[4 * i : 4 * i + 4] - LUFS_OFFSET) / 10)) for i in range(block_count)])))  # power mean of 4 bars
    features["intro_lufs"] = float(np.mean(blocks[:2]))
    loudest = int(np.argmax(blocks))
    features["loudest_block_lufs"] = float(blocks[loudest])
    features["loudest_block_position"] = loudest / max(block_count - 1, 1)
    features["loudest_minus_intro"] = features["loudest_block_lufs"] - features["intro_lufs"]
    features["buildup_lufs"] = float(np.mean(blocks[max(loudest - 2, 0) : loudest])) if loudest > 0 else float("nan")
    features["buildup_minus_intro"] = features["buildup_lufs"] - features["intro_lufs"] if loudest > 0 else float("nan")
    features["loudest_minus_buildup"] = features["loudest_block_lufs"] - features["buildup_lufs"] if loudest > 0 else float("nan")
    features["block_lufs_std"] = float(np.std(blocks))
    features["block_step_max"] = float(np.max(np.diff(blocks))) if block_count > 1 else 0.0
    for index in range(PROFILE_BLOCK_COUNT):
        features["first_blocks_%d" % index] = float(blocks[index]) if index < block_count else float("nan")
    resampled = np.interp(np.linspace(0, block_count - 1, PROFILE_RESAMPLED_POINTS), np.arange(block_count), blocks)
    for index, value in enumerate(resampled):
        features["resampled_%d" % index] = float(value)
    return features, bar_lufs


PROFILE_NAMES = (
    ["lufs_integrated", "lufs_range", "bars", "peak_db", "crest_db", "bar_lufs_p10", "bar_lufs_p50", "bar_lufs_p90", "intro_lufs", "loudest_block_lufs", "loudest_block_position", "loudest_minus_intro", "buildup_lufs", "buildup_minus_intro", "loudest_minus_buildup", "block_lufs_std", "block_step_max"]
    + ["first_blocks_%d" % i for i in range(PROFILE_BLOCK_COUNT)]
    + ["resampled_%d" % i for i in range(PROFILE_RESAMPLED_POINTS)]
)
