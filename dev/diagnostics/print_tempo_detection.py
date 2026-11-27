"""print_tempo_detection.py: runs the tempo detection (lib/beatgrid/tempo_detection.analyze) on one audio file and prints the result as JSON.
python dev/diagnostics/print_tempo_detection.py song.mp3 [--json out.json] [--verbose]"""

import argparse
import json

import _bootstrap  # noqa: F401
from lib.beatgrid.tempo_detection import analyze

argument_parser = argparse.ArgumentParser()
argument_parser.add_argument("file")
argument_parser.add_argument("--json")
argument_parser.add_argument("--verbose", action="store_true")
arguments = argument_parser.parse_args()
analysis = analyze(arguments.file, verbose=arguments.verbose)
analysis.pop("_events", None)
print(json.dumps(analysis, indent=1))
if arguments.json:
    json.dump(analysis, open(arguments.json, "w"), indent=1)
