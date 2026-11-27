"""usage: python ast_names_cmp.py OLD_ROOT NEW_ROOT  -- per .py file: sorted string constants, attribute names and keyword-argument names must be identical (verification step 6 of the handoff)."""

import ast, sys, pathlib

a, b = map(pathlib.Path, sys.argv[1:3])
bad = 0


def sig(p):
    t = ast.parse(p.read_text(encoding="utf-8"))
    return (sorted(n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, str)), sorted(n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)), sorted(k.arg for n in ast.walk(t) if isinstance(n, ast.Call) for k in n.keywords if k.arg))


for p in sorted(b.rglob("*.py")):
    q = a / p.relative_to(b)
    if not q.exists():
        print("NEW FILE", p.relative_to(b))
        continue
    if p.read_text(encoding="utf-8") == q.read_text(encoding="utf-8"):
        continue
    sa, sb = sig(q), sig(p)
    for name, x, y in zip(("strings", "attributes", "keywords"), sa, sb):
        if x != y:
            print("CHANGED", name, p.relative_to(b), sorted(set(x) ^ set(y))[:6])
            bad += 1
print("files with changed names/strings:", bad)
