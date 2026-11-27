"""Finds the folder Rekordbox the PROGRAM is installed in (not the library: master.db is found by lib/populate_env.py).
Standard library only; pyrekordbox, psutil and winreg are used when they are present.

"Install path" (setting REKORDBOX_INSTALL_PATH) always means the BASE folder that holds the versioned program folders,
so it keeps working after a Rekordbox update (a new versioned folder appears next to the old one):
  Windows  C:\\Program Files\\rekordbox            holds  rekordbox 7.2.1, rekordbox 7.2.2, ...   (Rekordbox 5/6: C:\\Program Files\\Pioneer)
  macOS    /Applications                          holds  rekordbox 7 (a folder that contains rekordbox.app), or rekordbox 7.app

Where it looks (everything is only tested for existence, nothing is written):
  1. the default folders: every Program Files folder (env vars + all drives) / rekordbox and / Pioneer, X:\\rekordbox,
     %LOCALAPPDATA%\\Programs\\rekordbox; macOS /Applications and ~/Applications
  2. pyrekordbox's own configuration (its install_dir)
  3. Windows registry uninstall entries named "rekordbox ..."
  4. a running rekordbox process (covers custom install locations)
"""

import os
import re
import string
import sys
from pathlib import Path
from typing import NamedTuple

# entry = one installed version inside a base folder: 'rekordbox 7.2.1', 'rekordbox 7', 'rekordbox 7.app', 'rekordbox.app'
ENTRY_PATTERN = re.compile(r"^rekordbox(?:\s+\d+(?:\.\d+)*)?(?:\.app)?$", re.IGNORECASE)
# an entry that can not be the base folder itself ('rekordbox' alone is the Windows base folder)
VERSIONED_PATTERN = re.compile(r"^rekordbox(?:\s+\d+(?:\.\d+)*(?:\.app)?|\.app)$", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)*")
PROCESS_NAMES = ("rekordbox.exe", "rekordbox")  # exact names only: rekordboxAgent / 'Upmgr rekordbox.exe' are helpers


class Installation(NamedTuple):
    base: Path
    entries: tuple  # versioned folders inside base, newest first
    sources: tuple  # how it was found


def parse_version(name):
    """'rekordbox 7.2.10' -> (7, 2, 10); 'rekordbox.app' -> (0,)."""
    match = NUMBER_PATTERN.search(name)
    return tuple(int(part) for part in match.group().split(".")) if match else (0,)


def install_entries(base):
    """Versioned program folders inside base, newest version first ([] when base is not a folder / unreadable)."""
    try:
        children = [child for child in Path(base).iterdir() if ENTRY_PATTERN.match(child.name) and child.is_dir()]
    except OSError:
        return []
    return sorted(children, key=lambda child: (parse_version(child.name), child.name.lower()), reverse=True)


def is_install_base(path):
    return bool(install_entries(path))


def base_for(path):
    """Any path that belongs to an installation (base folder, 'rekordbox 7.2.1' folder, rekordbox.app, the exe inside) -> its base folder, else None."""
    path = Path(path)
    topmost = None
    for candidate in (path, *path.parents):  # the highest 'rekordbox <version>' / '*.app' folder wins
        if VERSIONED_PATTERN.match(candidate.name):
            topmost = candidate
    if topmost is not None:
        return topmost.parent
    return path if is_install_base(path) else None


# ---------------------------------------------------------------------------------------
# where to look
# ---------------------------------------------------------------------------------------
def _windows_drives(environ):
    listdrives = getattr(os, "listdrives", None)  # Python 3.12+ on Windows
    if listdrives:
        try:
            return [Path(drive) for drive in listdrives()]
        except OSError:
            pass
    return [Path(f"{letter}:\\") for letter in string.ascii_uppercase if Path(f"{letter}:\\").exists()]


def default_bases(platform=None, environ=None, home=None):
    """[(base folder, source text)] of the default / common locations of this system (not checked for existence)."""
    platform = platform or sys.platform
    environ = os.environ if environ is None else environ
    home = Path(home) if home else Path.home()
    bases = []
    if platform == "win32":
        program_files = [Path(environ[name]) for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)") if environ.get(name)]
        drives = _windows_drives(environ)
        program_files += [drive / "Program Files" for drive in drives] + [drive / "Program Files (x86)" for drive in drives]
        for folder in program_files:
            bases += [(folder / "rekordbox", "default Program Files folder (Rekordbox 7)"), (folder / "Pioneer", "default Program Files folder (Rekordbox 5/6)")]
        bases += [(drive / "rekordbox", "drive root") for drive in drives]
        if environ.get("LOCALAPPDATA"):
            bases.append((Path(environ["LOCALAPPDATA"]) / "Programs" / "rekordbox", "per-user install folder"))
    elif platform == "darwin":
        bases += [(Path("/Applications"), "default /Applications folder"), (home / "Applications", "~/Applications folder")]
    return bases


def _pyrekordbox_bases():
    try:
        from pyrekordbox.config import get_config
    except ImportError:
        return []
    bases = []
    for section in ("rekordbox7", "rekordbox6", "rekordbox5"):
        try:
            install_dir = get_config(section).get("install_dir")
        except Exception:
            install_dir = None
        base = base_for(install_dir) if install_dir else None
        if base:
            bases.append((base, f"pyrekordbox configuration ({section})"))
    return bases


def _path_from_command(text):
    """'"C:\\x\\Uninstall rekordbox.exe" /S' or 'C:\\x\\a.exe /S' -> folder of the program ('' if nothing usable)."""
    text = (text or "").strip()
    if text.startswith('"'):
        end = text.find('"', 1)
        text = text[1:end] if end > 0 else text[1:]
    else:
        lowered = text.lower()
        end = lowered.find(".exe")
        text = text[: end + 4] if end >= 0 else text
    text = text.split(",")[0]  # DisplayIcon looks like 'C:\x\rekordbox.exe,0'
    path = Path(text)
    return path.parent if path.suffix else path


def _registry_bases():
    try:
        import winreg
    except ImportError:
        return []
    bases = []
    views = ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY), (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY), (winreg.HKEY_CURRENT_USER, 0))
    for hive, view in views:
        try:
            uninstall_key = winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall", 0, winreg.KEY_READ | view)
        except OSError:
            continue
        with uninstall_key:
            index = 0
            while True:
                try:
                    subkey_name = winreg.EnumKey(uninstall_key, index)
                except OSError:
                    break
                index += 1
                try:
                    with winreg.OpenKey(uninstall_key, subkey_name) as subkey:
                        display_name = str(winreg.QueryValueEx(subkey, "DisplayName")[0])
                        if not display_name.lower().startswith("rekordbox"):
                            continue
                        for value_name in ("InstallLocation", "UninstallString", "DisplayIcon"):
                            try:
                                folder = _path_from_command(str(winreg.QueryValueEx(subkey, value_name)[0]))
                            except OSError:
                                continue
                            base = base_for(folder) if str(folder) not in ("", ".") else None
                            if base:
                                bases.append((base, "Windows registry (installed programs)"))
                                break
                except OSError:
                    continue
    return bases


def _running_process_bases():
    try:
        import psutil
    except ImportError:
        return []
    bases = []
    try:
        for process in psutil.process_iter(["name", "exe"]):
            if (process.info.get("name") or "").lower() in PROCESS_NAMES and process.info.get("exe"):
                base = base_for(process.info["exe"])
                if base:
                    bases.append((base, "running Rekordbox process"))
    except Exception:
        pass
    return bases


# ---------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------
def find_installations(platform=None, environ=None, home=None, dynamic_sources=True):
    """Every Rekordbox program installation found, newest first: [Installation(base, entries, sources)].
    dynamic_sources=False skips pyrekordbox / registry / running process (used by the tests)."""
    platform = platform or sys.platform
    candidates = list(default_bases(platform, environ, home))
    if dynamic_sources:
        candidates += _pyrekordbox_bases()
        if platform == "win32":
            candidates += _registry_bases()
        candidates += _running_process_bases()
    found = {}
    for base, source in candidates:
        entries = install_entries(base)
        if not entries:
            continue
        key = os.path.normcase(os.path.abspath(base))
        previous = found.get(key)
        found[key] = Installation(Path(base), tuple(entries), (previous.sources if previous else ()) + ((source,) if not previous or source not in previous.sources else ()))
    return sorted(found.values(), key=lambda installation: parse_version(installation.entries[0].name), reverse=True)


def find_install_path(existing=None, force=False, **keyword_arguments):
    """(base folder or None, note). A value that is already set and still valid is kept unless force."""
    if existing and not force:
        base = base_for(existing)
        if base and is_install_base(base):
            return base, "kept from .env"
    installations = find_installations(**keyword_arguments)
    if not installations:
        return None, "no Rekordbox program folder found in the default or common locations"
    best = installations[0]
    return best.base, best.sources[0]


def target_bases(configured=None, **keyword_arguments):
    """Base folders a tool should work on: the configured one when valid, otherwise every installation found. -> ([Path], note)."""
    if configured:
        base = base_for(configured)
        if base and is_install_base(base):
            return [base], "from REKORDBOX_INSTALL_PATH / --install-path"
    return [installation.base for installation in find_installations(**keyword_arguments)], "auto-detected"
