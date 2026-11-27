"""print_tempo_sections.py: prints the tempo sections the grid pipeline finds in audio files (kicks/snares, bpm, fit rms, drift).
python dev/diagnostics/print_tempo_sections.py song1.mp3 song2.mp3"""

import sys

import _bootstrap  # noqa: F401
from lib.beatgrid.grid_pipeline import analyze

for audio_path in sys.argv[1:]:
    analysis = analyze(audio_path)
    print(f"{analysis['file'][:40]:40s} dur {analysis['duration_s']:6.1f} k{analysis['n_kicks']}/s{analysis['n_snares']}")
    for section in analysis["sections"]:
        drift_values = [drift for _, _, drift in section["drift"]]
        print(
            f"   {section['start_s']:6.1f}-{section['end_s']:6.1f} bpm {section['bpm']:9.4f} rms {section['rms_ms']:5.2f} inl {section['n_inl']:3d} " f"drift[{min(drift_values):+.1f},{max(drift_values):+.1f}]ms break@{section['broke_at']}"
            if drift_values
            else f"   {section['start_s']:6.1f}-{section['end_s']:6.1f} bpm {section['bpm']:9.4f} rms {section['rms_ms']:5.2f} inl {section['n_inl']:3d} nodrift break@{section['broke_at']}"
        )
