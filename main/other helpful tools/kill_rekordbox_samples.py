#!/usr/bin/env python3
"""kill_rekordbox_samples.py - rename the demo/sample files Rekordbox installs (DemoTrack.zip, ...) to <name>.old, in every
installed Rekordbox version. Run it after each Rekordbox update (an update puts the files back). Windows and macOS.
(Python port of 'Kill Rekordbox Samples' by Martian Moon, https://soundcloud.com/martianmoon)

The program folder comes from REKORDBOX_INSTALL_PATH (data/.env, written by SETUP), else it is auto-detected.
  python kill_rekordbox_samples.py                 rename the files
  python kill_rekordbox_samples.py --dry-run       only report
  python kill_rekordbox_samples.py --undo          rename <name>.old back
  python kill_rekordbox_samples.py --install-path "C:\\Program Files\\rekordbox"

Windows: Program Files is protected. If any rename is denied, the script asks Windows for administrator rights (UAC prompt) and
re-runs itself elevated in a new console window (--no-elevate switches that off). Close Rekordbox first.
macOS: Rekordbox lives in /Applications as 'rekordbox 7.app' or 'rekordbox 7/rekordbox.app'. The location of the bundled samples inside
it could not be confirmed online, so the files are searched for anywhere inside the install (a Mac user's copies of the OSC samples in
~/Music/PioneerDJ/Sampler are never touched). Changing files inside a .app can make macOS complain about its signature:
use --dry-run first and --undo to revert."""

import _bootstrap  # noqa: F401
import argparse
import os
import subprocess
import sys
from pathlib import Path

from lib import exit_pause, paths
from lib.rekordbox import install_locations

JUNK_FILES = ("DemoTrack.zip", "GROOVE_CIRCUIT_FACTORY_SAMPLES.spp", "MERGE FX.zip", "OSC_SAMPLER.zip")
SUFFIX = ".old"


def is_admin():
    """True when running with administrator rights on Windows (always False elsewhere)."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def relaunch_as_admin():
    """Re-run this script elevated (UAC prompt, new console window). True if Windows accepted the request."""
    import ctypes

    arguments = [argument for argument in sys.argv if argument != "--no-pause"]
    arguments = [os.path.abspath(arguments[0]), *arguments[1:], "--elevated"]
    # sys.executable is already the project .venv python (see _bootstrap)
    result = ctypes.windll.shell32.ShellExecuteW(None, "runas", sys.executable, subprocess.list2cmdline(arguments), os.getcwd(), 1)
    return result > 32  # <= 32 is an error code (5 = the user declined the UAC prompt)


def find_files(entry, name):
    """All files called `name` inside one versioned program folder / app bundle."""
    return [path for path in Path(entry).rglob(name) if path.is_file()]


def process_entry(entry, undo, dry_run):
    counts = {"changed": 0, "already": 0, "not found": 0, "denied": 0}
    for name in JUNK_FILES:
        if undo:
            found = find_files(entry, name + SUFFIX)
        else:
            found = find_files(entry, name)
            if not found and find_files(entry, name + SUFFIX):
                print(f"Already killed: {name}")
                counts["already"] += 1
                continue
        if not found:
            print(f"Not found:      {name}")
            counts["not found"] += 1
            continue
        for source in found:
            target = source.with_name(source.name[: -len(SUFFIX)]) if undo else source.with_name(source.name + SUFFIX)
            verb = "Restored" if undo else "Killed"
            if dry_run:
                print(f"Would rename:   {source.relative_to(entry)} -> {target.name}")
                counts["changed"] += 1
                continue
            try:
                os.replace(source, target)  # an older .old copy (file re-added by an update) is overwritten
                print(f"{verb}: {source.relative_to(entry)} -> {target.name}")
                counts["changed"] += 1
            except PermissionError:
                print(f"DENIED:         {source} (run as administrator / close Rekordbox)")
                counts["denied"] += 1
    return counts


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--dry-run", action="store_true")
    argument_parser.add_argument("--undo", action="store_true", help="rename <name>.old back to <name>")
    argument_parser.add_argument("--no-elevate", action="store_true", help="Windows: do not ask for administrator rights when renames are denied")
    argument_parser.add_argument("--elevated", action="store_true", help=argparse.SUPPRESS)  # set on the automatic admin re-run
    argument_parser.add_argument("--install-path", help="base folder of the Rekordbox program (default: REKORDBOX_INSTALL_PATH from .env, else auto-detect)")
    arguments = argument_parser.parse_args()

    configured = arguments.install_path or paths.load_env().get("REKORDBOX_INSTALL_PATH")
    bases, note = install_locations.target_bases(configured)
    if not bases:
        raise SystemExit("No Rekordbox program folder found. Pass --install-path <folder> or set REKORDBOX_INSTALL_PATH in data/.env.")
    print(f"Install base(s) {note}: " + ", ".join(str(base) for base in bases))
    total_denied = 0
    for base in bases:
        for entry in install_locations.install_entries(base):
            print(f"\n==> Processing: {entry.name}")
            total_denied += process_entry(entry, arguments.undo, arguments.dry_run)["denied"]
    if total_denied:
        if os.name == "nt" and not is_admin() and not arguments.no_elevate and not arguments.elevated:
            print(f"\n{total_denied} file(s) were denied. Requesting administrator rights (accept the Windows prompt) ...")
            if relaunch_as_admin():
                raise SystemExit("Continuing in the elevated window that just opened; this one can be closed.")
            raise SystemExit("Administrator rights were not granted. Right-click the console / .bat and 'Run as administrator', then retry.")
        hint = "close Rekordbox (and anything else using its folder) and retry" if is_admin() or arguments.elevated else "run as administrator"
        raise SystemExit(f"\n{total_denied} file(s) could not be renamed (permissions): {hint}.")


if __name__ == "__main__":
    exit_pause.run(main)
