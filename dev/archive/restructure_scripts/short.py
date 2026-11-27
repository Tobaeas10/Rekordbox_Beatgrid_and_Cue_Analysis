import ast,sys,pathlib,collections
for f in sys.argv[2:]:
    t=ast.parse(pathlib.Path(sys.argv[1],f).read_text())
    for fn in [t]+[n for n in ast.walk(t) if isinstance(n,ast.FunctionDef)]:
        c=collections.Counter()
        for n in ast.walk(fn):
            nm=n.id if isinstance(n,ast.Name) else n.arg if isinstance(n,ast.arg) else None
            if nm and len(nm)<=3 and nm not in('np','pd','self','os','sys','i','j','e','_'): c[nm]+=1
        if c: print(f,getattr(fn,'name','<module>'),dict(c))
