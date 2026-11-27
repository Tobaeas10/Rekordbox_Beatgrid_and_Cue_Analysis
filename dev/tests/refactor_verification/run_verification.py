"""run_verification.py: runs the whole refactoring safety net.
Usage (from anywhere): python dev/tests/refactor_verification/run_verification.py OLD_REPO_ROOT NEW_REPO_ROOT [subfolder ...]
  1. compile + undefined-name check of NEW          (check_undefined_names_and_compile.py; known false positives: star imports, one exec in dev scripts)
  2. every lib module imports (pyrekordbox / sqlalchemy stubbed)   (import_all_library_modules.py)
  3. module attribute check                          (check_module_attributes.py; must say 'missing attributes: 0')
  4. strings / attributes / keyword names unchanged  (ast_names_cmp.py; only intended changes may be listed)
  5. ASTs identical up to consistent renaming        (alpha_equivalence_cmp.py)
Moved files show up as NEW FILE / missing in steps 4 and 5: compare them by hand against their old path (diff) or give the subfolder list."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
old_root, new_root, *subfolders = sys.argv[1:]
steps = (
    ("1 compile + undefined names", ["check_undefined_names_and_compile.py", new_root]),
    ("2 import every lib module", ["import_all_library_modules.py", new_root]),
    ("3 module attributes", ["check_module_attributes.py", new_root]),
    ("4 strings / attributes / keywords", ["ast_names_cmp.py", old_root, new_root]),
    ("5 alpha equivalence", ["alpha_equivalence_cmp.py", old_root, new_root, *subfolders]),
)
for title, command in steps:
    print(f"\n===== {title}")
    sys.stdout.flush()
    subprocess.run([sys.executable, str(HERE / command[0]), *command[1:]])
