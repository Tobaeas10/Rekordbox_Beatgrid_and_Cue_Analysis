import ast,sys,pathlib,collections
root=pathlib.Path(sys.argv[1]); names=set(sys.argv[2].split(',')); subs=sys.argv[3:]
for p in sorted(root.rglob('*.py')):
    rel=str(p.relative_to(root))
    if 'archive' in p.parts or 'restructure_scripts' in p.parts: continue
    if subs and not any(rel.startswith(s) for s in subs): continue
    tree=ast.parse(p.read_text(encoding='utf-8'))
    res=collections.defaultdict(collections.Counter)
    def walk(node,func):
        for ch in ast.iter_child_nodes(node):
            f=func
            if isinstance(ch,(ast.FunctionDef,ast.AsyncFunctionDef)) and func=='<module>': f=ch.name
            nm=ch.id if isinstance(ch,ast.Name) else ch.arg if isinstance(ch,ast.arg) else None
            if nm in names: res[f][nm]+=1
            if isinstance(ch,ast.keyword) and ch.arg in names: res[f][ch.arg+'(kw)']+=1
            walk(ch,f)
    walk(tree,'<module>')
    for f,c in res.items(): print(f'{rel}::{f}', dict(c))
