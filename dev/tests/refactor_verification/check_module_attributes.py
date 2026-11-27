"""usage: python check_module_attributes.py ROOT - for every `from lib... import module [as alias]` / `import lib.x as alias`, checks that each `alias.name` used in the importing file exists at the top level of that module (catches renamed constants/functions that the undefined-name check cannot see). Skips archive."""

import ast, sys, pathlib, importlib

root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root))
bad = 0


def toplevel(mod):
    p = root / (mod.replace(".", "/") + ".py")
    if not p.exists():
        return None
    t = ast.parse(p.read_text(encoding="utf-8"))
    names = set()
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for tg in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                for x in ast.walk(tg):
                    if isinstance(x, ast.Name):
                        names.add(x.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, (ast.For, ast.If, ast.Try, ast.With)):
            for x in ast.walk(n):
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                    names.add(x.id)
                if isinstance(x, (ast.FunctionDef, ast.ClassDef)):
                    names.add(x.name)
                if isinstance(x, (ast.Import, ast.ImportFrom)):
                    for a in x.names:
                        names.add((a.asname or a.name).split(".")[0])
    return names


for p in sorted(root.rglob("*.py")):
    if "archive" in p.parts or "restructure_scripts" in p.parts:
        continue
    tree = ast.parse(p.read_text(encoding="utf-8"))
    alias = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("lib"):
            for a in n.names:
                if (root / (n.module.replace(".", "/") + "/" + a.name + ".py")).exists():
                    alias[a.asname or a.name] = n.module + "." + a.name
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("lib.") and a.asname:
                    alias[a.asname] = a.name
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("lib") and (root / (n.module.replace(".", "/") + ".py")).exists():
            names = toplevel(n.module)
            for a in n.names:
                if a.name != "*" and a.name not in names:
                    print("MISSING IMPORT", p.relative_to(root), f"from {n.module} import {a.name}", n.lineno)
                    bad += 1
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
            names = toplevel(alias[n.value.id])
            if names is not None and n.attr not in names:
                print("MISSING", p.relative_to(root), f"{n.value.id}.{n.attr}", f"(module {alias[n.value.id]})", n.lineno)
                bad += 1
print("missing attributes:", bad)
