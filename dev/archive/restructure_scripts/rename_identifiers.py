"""Rename code identifiers (variables, parameters, keyword arguments) by AST position, never strings/attributes/dict keys.
usage: python rename_identifiers.py PROJECT_ROOT old=new [old=new ...]   Skips a file (and reports it) when the new name already occurs in it."""
import ast, sys, pathlib

root = pathlib.Path(sys.argv[1])
mapping = dict(a.split('=') for a in sys.argv[2:])
files = [p for p in root.rglob('*.py') if 'archive' not in p.parts and 'restructure_scripts' not in p.parts]
total = 0
for p in sorted(files):
    text = p.read_text(encoding='utf-8')
    tree = ast.parse(text)
    present = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name): present.add(n.id)
        elif isinstance(n, ast.arg): present.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)): present.add(n.name)
        elif isinstance(n, ast.keyword) and n.arg: present.add(n.arg)
        elif isinstance(n, ast.alias): present.add((n.asname or n.name).split('.')[0])
        elif isinstance(n, ast.ExceptHandler) and n.name: present.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)): present.update(n.names)
    # attribute names that equal the new name are harmless; only bare identifiers matter
    use = {}
    for old, new in mapping.items():
        if old not in present: continue
        if new in present:
            print(f'SKIP {p.relative_to(root)}: {new} already used (old name {old} kept)'); continue
        if any(isinstance(n, ast.ExceptHandler) and n.name == old or isinstance(n, (ast.Global, ast.Nonlocal)) and old in n.names for n in ast.walk(tree)):
            print(f'SKIP {p.relative_to(root)}: {old} used as except/global name'); continue
        use[old] = new
    if not use: continue
    b = text.encode('utf-8'); offs = [0]
    for ln in b.split(b'\n'): offs.append(offs[-1] + len(ln) + 1)
    edits = []
    skip_kw = set()   # keywords of dict(...)/SimpleNamespace(...) are data keys, not parameters
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id in ('dict', 'SimpleNamespace', 'namedtuple')) or (isinstance(n.func, ast.Attribute) and n.func.attr in ('SimpleNamespace', 'namedtuple'))):
            skip_kw.update(id(k) for k in n.keywords)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in use: edits.append((offs[n.lineno - 1] + n.col_offset, len(n.id), use[n.id]))
        elif isinstance(n, ast.arg) and n.arg in use: edits.append((offs[n.lineno - 1] + n.col_offset, len(n.arg), use[n.arg]))
        elif isinstance(n, ast.keyword) and n.arg in use and id(n) not in skip_kw: edits.append((offs[n.lineno - 1] + n.col_offset, len(n.arg), use[n.arg]))
    for s, l, new in sorted(edits, reverse=True):
        b = b[:s] + new.encode() + b[s + l:]
    p.write_text(b.decode('utf-8'), encoding='utf-8'); total += len(edits)
    print(f'{p.relative_to(root)}: {len(edits)} edits ({", ".join(use)})')
print('total edits', total)
