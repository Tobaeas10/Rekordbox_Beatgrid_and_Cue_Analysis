import sys, types, importlib, pkgutil

root = sys.argv[1]
sys.path.insert(0, root)
from unittest.mock import MagicMock

for m in ["pyrekordbox", "pyrekordbox.masterdb", "pyrekordbox.db6", "pyrekordbox.anlz", "sqlalchemy", "sqlalchemy.orm"]:
    sys.modules.setdefault(m, MagicMock())
bad = 0
import lib

for mi in pkgutil.walk_packages(lib.__path__, "lib."):
    try:
        importlib.import_module(mi.name)
    except Exception as e:
        print("IMPORT FAIL", mi.name, repr(e)[:150])
        bad += 1
print("import problems", bad)
