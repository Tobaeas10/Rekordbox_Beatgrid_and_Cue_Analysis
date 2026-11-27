import ast, builtins, sys, py_compile, types
from pathlib import Path

R = Path(sys.argv[1])
bad = 0
files = [p for p in R.rglob("*.py") if "_legacy_unsorted" not in p.parts and "archive" not in p.parts and "restructure_scripts" not in p.parts]
for p in files:
    try:
        py_compile.compile(str(p), doraise=True)
    except Exception as e:
        print("COMPILE", p.relative_to(R), e)
        bad += 1
        continue
    tree = ast.parse(p.read_text(encoding="utf-8"))
    d = set(dir(builtins)) | {"__file__", "__name__", "__doc__"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            d.add(n.name)
        if isinstance(n, ast.arg):
            d.add(n.arg)
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            d.add(n.id)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                d.add((a.asname or a.name).split(".")[0])
        if isinstance(n, ast.ExceptHandler) and n.name:
            d.add(n.name)
    u = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in d:
            u.setdefault(n.id, n.lineno)
    if u:
        print("UNDEFINED", p.relative_to(R), u)
        bad += 1
print("files", len(files), "problems", bad)
