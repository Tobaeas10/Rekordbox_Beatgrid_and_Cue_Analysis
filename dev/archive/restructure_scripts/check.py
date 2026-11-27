import ast, builtins, sys, py_compile, importlib, types
from pathlib import Path
R = Path('/home/claude/dj_library_analysis')
files = [p for p in R.rglob('*.py') if '_legacy_unsorted' not in p.parts and 'archive' not in p.parts]
bad = 0
for p in files:
    try: py_compile.compile(str(p), doraise=True)
    except Exception as e: print('COMPILE', p.relative_to(R), e); bad += 1; continue
    tree = ast.parse(p.read_text(encoding='utf-8'))
    defined = set(dir(builtins)) | {'__file__', '__name__', '__doc__'}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): defined.add(n.name)
        if isinstance(n, ast.arg): defined.add(n.arg)
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)): defined.add(n.id)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names: defined.add((a.asname or a.name).split('.')[0])
        if isinstance(n, ast.ExceptHandler) and n.name: defined.add(n.name)
    used = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined: used.setdefault(n.id, n.lineno)
    if used: print('UNDEFINED', p.relative_to(R), used); bad += 1
    # unused imports (simple)
print('files', len(files), 'problems', bad)
