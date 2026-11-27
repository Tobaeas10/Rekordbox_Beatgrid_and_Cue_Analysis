"""timing_log.py - optional timing instrumentation (OFF unless env RB_TIMING=1, set by `run_prediction_pipeline.py --timing`).
Every worker job (grid / genre / cue) records wall time + CPU time (all threads of the process) and the INCLUSIVE time of its main phases
(decode, band envelopes, tempo detection, each genre feature block, ...). The parent records its own spans (database open, selection, apply/commit per song, waiting).
All records are appended as JSON lines to one file (env RB_TIMING_FILE, inherited by the workers); `print_summary()` turns them into a table at the end of the run.
Nothing here changes any result: probes only wrap functions and measure them."""

import functools
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

_lock = threading.Lock()
_phases = defaultdict(lambda: [0.0, 0])  # phase name -> [seconds (summed over threads, inclusive), calls] of the CURRENT job in this process
_installed = False

# (module, function) pairs that are wrapped inside the worker processes; times are INCLUSIVE (a phase may contain another one)
PROBES = [
    ("lib.beatgrid.tempo_detection", "load_audio"),
    ("lib.beatgrid.tempo_detection", "analyze"),
    ("lib.beatgrid.tempo_detection", "detect_kicks"),
    ("lib.beatgrid.tempo_detection", "detect_snares"),
    ("lib.beatgrid.tempo_detection", "scan_bpm"),
    ("lib.audio_features", "band_envelopes_1ms"),
    ("lib.audio_features", "compute_beat_features"),
    ("lib.genre.features", "tempo_features"),
    ("lib.genre.features", "rhythm_features"),
    ("lib.genre.features", "spectral_features"),
    ("lib.genre.features", "loudness_features"),
    ("lib.genre.texture", "_stft_power"),
    ("lib.genre.texture", "texture_features"),
    ("lib.genre.tonal", "tonal_features"),
    ("lib.genre.loudness", "decode_stereo"),
    ("lib.genre.loudness", "weighted_power"),
    ("lib.genre.loudness", "loudness_profile"),
    ("lib.cues.cue_predictor", "grid_features"),
    ("lib.cues.cue_predictor", "predict"),
    ("lib.cues.cue_predictor", "models"),
    ("lib.genre.predictor", "predict"),
    ("lib.genre.features", "texture_features"),
    ("lib.genre.features", "tonal_features"),
    ("lib.beatgrid.grid_pipeline", "probe_header"),
    ("lib.beatgrid.grid_pipeline", "get_events"),
    ("lib.beatgrid.grid_pipeline", "add_novelty"),
    ("lib.beatgrid.grid_pipeline", "add_bass"),
    ("lib.beatgrid.grid_pipeline", "block_scans"),
    ("lib.beatgrid.grid_pipeline", "find_sections"),
    ("lib.beatgrid.grid_pipeline", "fit_section"),
    ("lib.beatgrid.grid_pipeline", "select_phase"),
    ("lib.beatgrid.grid_pipeline", "fix_parity"),
    ("lib.beatgrid.grid_pipeline", "pick_downbeat"),
    ("lib.beatgrid.grid_pipeline", "fine_adjust"),
    ("lib.beatgrid.grid_pipeline", "assess"),
    ("lib.beatgrid.grid_pipeline", "build_grid"),
    ("lib.beatgrid.track_job", "measure_timeline_offset"),
    ("lib.beatgrid.track_job", "detect"),
    ("lib.beatgrid.track_job", "build_grid_advanced"),
    ("lib.beatgrid.review_flags", "review_level"),
]


def enabled():
    return os.environ.get("RB_TIMING") == "1"


def enable(directory):
    """Parent: switch timing on for this run and all worker processes started afterwards. Returns the log file path."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = Path(directory) / f"timing_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    path.write_text("", encoding="utf-8")
    os.environ["RB_TIMING"] = "1"
    os.environ["RB_TIMING_FILE"] = str(path)
    return path


def _write(record):
    path = os.environ.get("RB_TIMING_FILE")
    if not path:
        return
    line = (json.dumps(record) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)  # one small append per record: safe between processes
    try:
        os.write(descriptor, line)
    finally:
        os.close(descriptor)


def _wrap_phase(function, name):
    @functools.wraps(function)
    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            with _lock:
                entry = _phases[name]
                entry[0] += elapsed
                entry[1] += 1

    return timed


def install_probes():
    """Worker side, once per process: wrap the probe functions. Missing modules/functions are skipped silently."""
    global _installed
    if _installed:
        return
    _installed = True
    import importlib

    for module_name, function_name in PROBES:
        try:
            module = importlib.import_module(module_name)
            function = getattr(module, function_name)
            if not getattr(function, "__wrapped_by_timing__", False):
                wrapper = _wrap_phase(function, f"{module_name.split('.')[-1]}.{function_name}")
                wrapper.__wrapped_by_timing__ = True
                setattr(module, function_name, wrapper)
        except Exception:
            continue


def job(step):
    """Decorator for the worker job functions (`job`, `fjob`, `pjob`): same arguments and return value, plus one timing record per call."""

    def decorate(function):
        @functools.wraps(function)
        def wrapper(job_arguments, *args, **kwargs):
            if not enabled():
                return function(job_arguments, *args, **kwargs)
            install_probes()
            with _lock:
                _phases.clear()
            wall_start, cpu_start, process_start = time.perf_counter(), time.process_time(), time.time()
            try:
                return function(job_arguments, *args, **kwargs)
            finally:
                wall, cpu = time.perf_counter() - wall_start, time.process_time() - cpu_start
                with _lock:
                    phases = {name: [round(seconds, 3), calls] for name, (seconds, calls) in _phases.items()}
                    _phases.clear()
                track = job_arguments.get("id") if isinstance(job_arguments, dict) else None
                _write(dict(kind="job", step=step, id=str(track), pid=os.getpid(), started=round(process_start, 3), wall=round(wall, 3), cpu=round(cpu, 3), phases=phases))

        return wrapper

    return decorate


class span:
    """Parent side: `with timing_log.span('grid', 'apply+commit', id=track_id): ...` records wall time of a block (no-op when timing is off)."""

    def __init__(self, step, name, **extra):
        self.step, self.name, self.extra = step, name, extra

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if enabled():
            _write(dict(kind="span", step=self.step, name=self.name, wall=round(time.perf_counter() - self.start, 3), **self.extra))
        return False


def timed_call(step, name):
    """Decorator for parent-side functions: records every call as a span."""

    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            with span(step, name):
                return function(*args, **kwargs)

        return wrapper

    return decorate


def mark(step, name, seconds, **extra):
    """Parent side: record a duration that was measured elsewhere (e.g. time from 'started' to 'done' of a song, or the step total)."""
    if enabled():
        _write(dict(kind="span", step=step, name=name, wall=round(seconds, 3), **extra))


def _load(path):
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            pass
    return records


def summary_text(path):
    records = _load(path)
    jobs = [r for r in records if r["kind"] == "job"]
    spans = [r for r in records if r["kind"] == "span"]
    lines = ["", "=" * 100, "TIMING SUMMARY (wall = real seconds, cpu = CPU seconds of the job's process; cpu/wall > 1 means several threads ran, < 1 means waiting)", "=" * 100]
    lines.append(f"{'step':<8}{'jobs':>5}{'wall sum':>10}{'wall avg':>10}{'wall max':>10}{'cpu avg':>9}{'cpu/wall':>9}   worker jobs")
    for step in ("grid", "genre", "cue"):
        rows = [r for r in jobs if r["step"] == step]
        if not rows:
            continue
        wall_sum, cpu_sum = sum(r["wall"] for r in rows), sum(r["cpu"] for r in rows)
        lines.append(f"{step:<8}{len(rows):>5}{wall_sum:>10.1f}{wall_sum / len(rows):>10.2f}{max(r['wall'] for r in rows):>10.2f}{cpu_sum / len(rows):>9.2f}{cpu_sum / max(wall_sum, 1e-9):>9.2f}")
    lines.append("")
    lines.append("Phases inside the jobs (INCLUSIVE seconds, average per job; a phase can contain others, and threads inside a job can add up to more than the job's wall time):")
    for step in ("grid", "genre", "cue"):
        rows = [r for r in jobs if r["step"] == step]
        if not rows:
            continue
        totals = defaultdict(lambda: [0.0, 0])
        for r in rows:
            for name, (seconds, calls) in r["phases"].items():
                totals[name][0] += seconds
                totals[name][1] += calls
        lines.append(f"  [{step}] job wall avg {sum(r['wall'] for r in rows) / len(rows):.2f}s over {len(rows)} job(s)")
        accounted = 0.0
        for name, (seconds, calls) in sorted(totals.items(), key=lambda item: -item[1][0]):
            lines.append(f"      {name:<36}{seconds / len(rows):>8.2f}s avg   {calls / len(rows):>5.1f} calls/job")
    lines.append("")
    lines.append("Parent process (single thread, blocks scheduling and the table): wall seconds")
    by_name = defaultdict(list)
    for r in spans:
        by_name[(r["step"], r["name"])].append(r["wall"])
    for (step, name), values in sorted(by_name.items()):
        lines.append(f"  {step:<7}{name:<40}{len(values):>4}x   sum {sum(values):>7.2f}s   avg {sum(values) / len(values):>6.2f}s   max {max(values):>6.2f}s")
    if jobs:
        starts = [r["started"] for r in jobs]
        ends = [r["started"] + r["wall"] for r in jobs]
        busy = sum(r["wall"] for r in jobs)
        elapsed = max(ends) - min(starts)
        workers = len({r["pid"] for r in jobs})
        lines.append("")
        lines.append(f"Workers used: {workers} process(es); first job start to last job end: {elapsed:.1f}s; summed job wall: {busy:.1f}s -> average parallelism {busy / max(elapsed, 1e-9):.2f}")
        lines.append(f"Per song worker time (grid + genre + cue wall summed): {busy / max(len({r['id'] for r in jobs}), 1):.1f}s")
    lines.append(f"Raw records: {path}")
    return "\n".join(lines)


def print_summary(path=None):
    path = path or os.environ.get("RB_TIMING_FILE")
    if not path or not Path(path).exists():
        return
    text = summary_text(path)
    print(text, flush=True)
    Path(str(path).replace(".jsonl", ".txt")).write_text(text, encoding="utf-8")
