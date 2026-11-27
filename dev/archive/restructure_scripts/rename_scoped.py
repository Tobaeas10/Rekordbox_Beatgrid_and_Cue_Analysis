"""usage: python rename_scoped.py ROOT SPECFILE   (new name ending in ! = skip the clash check, use when the same new name is deliberately reused in several runs)
      spec lines: 'relative/file.py::function old=new old=new' (function '*' = whole file).
Renames Name/arg nodes only (never keywords, attributes, strings, dict keys) inside the named function (incl. nested). Skips a scope when the new name already occurs in that file."""
import ast,sys,pathlib
root=pathlib.Path(sys.argv[1]); total=0
byfile={}
for line in pathlib.Path(sys.argv[2]).read_text().splitlines():
    line=line.strip()
    if not line or line.startswith('#'): continue
    head,*pairs=line.split(); f,fn=head.split('::')
    byfile.setdefault(f,[]).append((fn,dict(p.split('=') for p in pairs)))
for f,scopes in byfile.items():
    p=root/f; text=p.read_text(encoding='utf-8'); tree=ast.parse(text)
    present={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}|{n.arg for n in ast.walk(tree) if isinstance(n,ast.arg)}|{n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef))}|{(a.asname or a.name).split('.')[0] for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom)) for a in n.names}
    b=text.encode(); offs=[0]
    for ln in b.split(b'\n'): offs.append(offs[-1]+len(ln)+1)
    edits=[]
    for fn,mp in scopes:
        nodes=[tree] if fn=='*' else [n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==fn]
        if not nodes: print('NO SCOPE',f,fn); continue
        for old,new in mp.items():
            local=set()
            for sc in nodes:
                local|={n.id for n in ast.walk(sc) if isinstance(n,ast.Name)}|{n.arg for n in ast.walk(sc) if isinstance(n,ast.arg)}
            modlevel={n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}|{(a.asname or a.name).split('.')[0] for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) for a in n.names}|{t.id for n in tree.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name)}
            force=new.endswith('!'); new=new.rstrip('!')
            if not force and (new in local or new in modlevel): print('SKIP (new name exists in scope)',f,fn,old,'->',new); continue
            c=0
            for sc in nodes:
                for n in ast.walk(sc):
                    if isinstance(n,ast.Name) and n.id==old: edits.append((offs[n.lineno-1]+n.col_offset,len(old),new)); c+=1
                    elif isinstance(n,ast.arg) and n.arg==old: edits.append((offs[n.lineno-1]+n.col_offset,len(old),new)); c+=1
            if c==0: print('NOTHING',f,fn,old)
    edits=sorted(set(edits),reverse=True)
    for s,l,new in edits: b=b[:s]+new.encode()+b[s+l:]
    p.write_text(b.decode(),encoding='utf-8'); total+=len(edits); print(f,len(edits),'edits')
print('total',total)
