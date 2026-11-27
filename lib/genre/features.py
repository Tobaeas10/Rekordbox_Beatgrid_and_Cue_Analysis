"""Hand-made genre features per track (docs/handoff_genre.md section 5.3, T5): tempo, rhythm pattern, spectral level statistics and absolute loudness profile.
Everything is computed on the track's STORED beat grid (PQTZ beats as (beat_in_bar, tempo_x100, ms)), re-using the cue pipeline's tables:
  BE (beats, 4 bands, [pre, onset, sustain]) is normalised per song -> only patterns/shape; BX (beats, 2 eighths, 22) holds absolute dB levels, fluxes, centroid, rolloff.
Feature names are stable; every group carries a version number so only changed groups need recomputing (FEATURE_VERSIONS)."""

import numpy as np

from lib.genre import loudness
from lib.genre.texture import texture_features
from lib.genre.tonal import tonal_features

FEATURE_VERSIONS = {"tempo": 2, "rhythm": 1, "spectral": 1, "loudness": 1, "texture": 1, "tonal": 1}
BAND_GROUPS = {"low": (0, 4), "mid": (4, 7), "high": (7, 10)}  # BX bands: 30-250 Hz, 250-2000 Hz, 2-12 kHz


def tempo_sections(beats):
    """Runs of equal tempo in the stored grid: list of (first beat index, beat count, tempo_x100)."""
    sections = []
    for index, beat in enumerate(beats):
        if sections and sections[-1][2] == beat[1]:
            sections[-1][1] += 1
        else:
            sections.append([index, 1, beat[1]])
    return sections


def tempo_features(track, beats):
    """bpm of the dominant (longest) tempo section plus tempo-change facts: number of sections, share of the dominant section, bpm range."""
    sections = tempo_sections(beats)
    bpm = float(track["bpm"])
    total = sum(section[1] for section in sections)
    bpms = [section[2] / 100.0 for section in sections]
    return {"tp_bpm": bpm, "tp_log_bpm": float(np.log2(bpm)), "tp_half_time_bpm": bpm / 2 if bpm > 100 else bpm, "tp_sections": float(len(sections)), "tp_dominant_share": float(max(section[1] for section in sections) / total), "tp_bpm_min": float(min(bpms)), "tp_bpm_max": float(max(bpms))}


def rhythm_features(track):
    """Average bar pattern (shape only): onset energy per band x beat-in-bar (4x4) from BE, flux per band group x 8th-in-bar (3x8) from BX, density, off-beat ratio."""
    features = {}
    beat_table = np.asarray(track["BE"], np.float32)
    bar_count = len(beat_table) // 4
    onset = beat_table[: bar_count * 4, :, 1].reshape(bar_count, 4, 4).mean(0)  # (beat, band)
    onset = onset / (onset.mean(0, keepdims=True) + 1e-6)
    for beat in range(4):
        for band in range(4):
            features["rh_onset_b%d_band%d" % (beat, band)] = float(onset[beat, band])
    band_table = np.asarray(track["BX"], np.float32).reshape(-1, 22)
    slot_bars = len(band_table) // 8
    band_table = band_table[: slot_bars * 8]
    for name, (first, last) in BAND_GROUPS.items():
        flux = band_table[:, 10 + first : 10 + last].mean(1)
        per_slot = flux.reshape(slot_bars, 8)
        pattern = per_slot.mean(0)
        pattern = pattern / (pattern.mean() + 1e-6)
        for slot in range(8):
            features["rh_flux_%s_s%d" % (name, slot)] = float(pattern[slot])
        features["rh_offbeat_ratio_" + name] = float(per_slot[:, 1::2].mean() / (per_slot[:, 0::2].mean() + 1e-6))
        features["rh_density_" + name] = float(np.mean(flux > 2 * np.median(flux) + 1e-6))
    return features


def spectral_features(track):
    """Absolute band level statistics (dB, P10/P50/P90 over the track) of the 10 bands, centroid/rolloff statistics, low-minus-mid balance."""
    features = {}
    band_table = np.asarray(track["BX"], np.float32).reshape(-1, 22)
    for band in range(10):
        for percentile in (10, 50, 90):
            features["sp_level_b%d_p%d" % (band, percentile)] = float(np.percentile(band_table[:, band], percentile))
    for name, column in (("centroid", 20), ("rolloff", 21)):
        features["sp_%s_p50" % name] = float(np.percentile(band_table[:, column], 50))
        features["sp_%s_p90" % name] = float(np.percentile(band_table[:, column], 90))
    features["sp_low_minus_mid_db"] = float(np.median(band_table[:, 0:4].mean(1) - band_table[:, 4:7].mean(1)))
    return features


def loudness_features(path, beats, decoded=None):
    """K-weighted per-bar loudness profile (absolute) from a stereo decode, plus stereo width (side vs mid level in dB)."""
    from lib.cues import cue_predictor

    times, first_downbeat_index, _ = cue_predictor.grid_info(beats)
    stereo, rate = decoded or loudness.decode_stereo(path)
    profile, _ = loudness.loudness_profile(stereo, rate, times, first_downbeat_index, bars=loudness.bar_boundaries_from_beats(beats, stereo.shape[1] / rate))
    mid, side = (stereo[0] + stereo[1]) / 2, (stereo[0] - stereo[1]) / 2
    width_db = 10 * np.log10((np.mean(side.astype(np.float64) ** 2) + 1e-12) / (np.mean(mid.astype(np.float64) ** 2) + 1e-12))
    features = {"ld_" + name: value for name, value in profile.items()}
    features["ld_width_db"] = float(width_db)
    return features


def dominant_section_beats(beats):
    """The beats of the longest constant-tempo section (all beats if the grid has one tempo)."""
    sections = tempo_sections(beats)
    if not sections:
        return beats  # degenerate grid (too few beats): caller's length checks report it instead of crashing
    first, count, _ = max(sections, key=lambda section: section[1])
    return beats[first : first + count]


def extract_track_features(path, beats):
    """All groups for one track. Returns (feature dict, error string or None). Tracks with several tempo sections ARE processed: tempo/rhythm/spectral tables come from the
    longest constant section (rows after its end are cut off), loudness follows the real bars of the whole grid, tp_* features describe the tempo changes.
    Speed (wip30): the stereo decode runs in a thread next to the mono analysis (ffmpeg is a separate process), texture and tonal share ONE spectrogram."""
    from concurrent.futures import ThreadPoolExecutor
    from lib.cues import cue_predictor
    from lib.genre import texture

    section_beats = dominant_section_beats(beats)
    with ThreadPoolExecutor(max_workers=1) as thread:
        stereo_decode = thread.submit(loudness.decode_stereo, path)
        track, error = cue_predictor.grid_features(path, section_beats, [])
        if track is None:
            return None, error
        if len(section_beats) < len(beats):
            first_downbeat = next((index for index, beat in enumerate(section_beats) if beat[0] == 1), 0)
            valid_beats = len(section_beats) - first_downbeat
            if valid_beats < 64:
                return None, "longest tempo section too short (%d beats)" % valid_beats
            track = dict(track, BE=track["BE"][:valid_beats], BX=track["BX"][:valid_beats])
        features = {}
        features.update(tempo_features(track, beats))
        for group in (rhythm_features, spectral_features):
            features.update(group(track))
        decoded = stereo_decode.result()
    features.update(loudness_features(path, beats, decoded))
    bar_times = loudness.bar_boundaries_from_beats(beats, decoded[0].shape[1] / decoded[1])
    mono = texture.mono_mix(decoded[0])
    stft = texture._stft_power(mono, decoded[1]) if len(mono) >= texture.N_FFT * 4 else None  # both groups need the identical spectrogram
    del mono
    features.update(texture_features(decoded[0], decoded[1], bar_times, stft=stft))
    features.update(tonal_features(decoded[0], decoded[1], bar_times, stft=stft))
    features["versions"] = dict(FEATURE_VERSIONS)
    return features, None
