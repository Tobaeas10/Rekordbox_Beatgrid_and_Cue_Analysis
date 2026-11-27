"""Small helpers for readable console output: colours (only on a real terminal, off with NO_COLOR), cleaned track names, section headers, one-line summaries,
and ONE 'restart Rekordbox' hint per run (the combined script collects the hints of its steps and prints them once at the end). Standard library only."""

import os
import re
import sys

_CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "cyan": "36"}
_enabled = None
restart_hints = []  # texts collected while collect_hints is True
collect_hints = False  # set by main/run_prediction_pipeline.py: it prints the collected hints once at the end


def color_enabled():
    global _enabled
    if _enabled is None:
        _enabled = bool(sys.stdout and sys.stdout.isatty()) and not os.environ.get("NO_COLOR")
        if _enabled and os.name == "nt":
            os.system("")  # switches the Windows console to ANSI colour mode
    return _enabled


def style(text, *names):
    return "\033[%sm%s\033[0m" % (";".join(_CODES[n] for n in names), text) if color_enabled() else str(text)


def clean_name(name):
    """'  - JUB & RENZO - NEXHYP' / 'Dubruvvas  - Lmk' -> 'JUB & RENZO - NEXHYP' / 'Dubruvvas - Lmk'"""
    return re.sub(r"\s+", " ", str(name or "")).strip(" -").replace(" - - ", " - ")


def header(title, explain=None):
    """Section header of a pipeline step; explain = one dim line saying what the step does."""
    print("\n" + style("== " + title + " ==", "bold", "cyan"), flush=True)
    if explain:
        print(style(explain, "dim"), flush=True)


def selection_line(described, selected, to_do, skipped=None, dry_run=False):
    text = "%s: %d selected, %d to do" % (described, selected, to_do)
    if skipped:
        text += "   (skipped: " + ", ".join("%s x%d" % (reason, count) for reason, count in dict(skipped).items()) + ")"
    print(text + (style("   [DRY RUN]", "yellow") if dry_run else ""), flush=True)


def restart_hint(text):
    if collect_hints:
        if text not in restart_hints:
            restart_hints.append(text)
    else:
        print(style("IMPORTANT: ", "bold", "yellow") + text, flush=True)


def cue_line(position, total, name, prediction, n_cues):
    """One readable line per track: cue count, drop 1 / drop 2 bars, fakeout, confidence (D = start of drop 1, e1 = its end, H = start of drop 2, e2 = its end)."""

    def bars(a, b):
        return "%d-%d" % (a, b) if a is not None and b is not None else "-"

    confidence = min(prediction.get("conf_D") or 0, prediction.get("conf_e1") or 0)
    parts = ["drop 1: bar " + bars(prediction.get("D"), prediction.get("e1"))]
    if prediction.get("H") is not None:
        parts.append("drop 2: bar " + bars(prediction.get("H"), prediction.get("e2")))
    if prediction.get("fk1") is not None:
        parts.append("fakeout %g" % prediction["fk1"])
    mark = style("OK ", "green") if confidence >= 0.7 else style("?? ", "yellow")
    conf = "conf %d%%" % round(100 * confidence)
    print("[%d/%d] %s%s  %s  %s" % (position, total, mark, clean_name(name), style(" | ".join(["%d cues" % n_cues] + parts), "dim"), style(conf, "yellow" if confidence < 0.7 else "dim")), flush=True)
