"""grid_writer.py: compute_grid(...) detects the beat grid of one track and returns it.
Command line version (detect, compare with the stored grid, optionally write the .DAT): dev/tools/write_grid_for_single_track.py"""

from pathlib import Path

from lib.rekordbox import anlz_files
from lib.beatgrid import grid_pipeline
from lib.beatgrid import track_job


def compute_grid(audio, extended_analysis_path, cache, track_id, rekordbox_bpm=None):
    """Detect and build the grid for one track. Returns dict(built, secs, level, why, model_ms, status, dur)."""
    Path(cache).mkdir(parents=True, exist_ok=True)
    container_header = grid_pipeline.probe_header(audio)
    try:
        waveform_offset = track_job.measure_timeline_offset(cache, track_id, audio, extended_analysis_path)
    except Exception:
        waveform_offset = None
    model_ms, status = grid_pipeline.container_offset_ms(container_header, waveform_offset)
    events, sections = track_job.detect(cache, audio, track_id, rekordbox_bpm)
    built = track_job.build_grid_advanced(events, sections, model_ms, audio)
    assessment_level, assessment_notes = grid_pipeline.assess(events, sections, events["dur"]) if sections else ("check", ["no grid"])
    from lib.beatgrid import review_flags

    review_flag_level, review_flag_reasons = review_flags.review_level(sections, assessment_level, assessment_notes, events["dur"])
    needs_review = review_flag_level is not None
    return dict(built=built, secs=sections, level=assessment_level, why=assessment_notes, model_ms=model_ms, status=status, dur=events["dur"], review=needs_review, review_level=review_flag_level, review_why=review_flag_reasons)
