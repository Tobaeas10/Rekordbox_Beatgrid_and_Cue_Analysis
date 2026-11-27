import sys,json,importlib.util,numpy as np
def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sys.modules[name]=m; sp.loader.exec_module(m); return m
mode=sys.argv[1]
if mode=='old':
    sys.path.insert(0,'old/dev/phrasing'); sys.path.insert(0,'old')
    import ast,types
    src=open('old/dev/phrasing/cdec6.py').read(); tree=ast.parse(src)
    keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in('decode_phase','decode','lo') or isinstance(n,ast.Assign) and any(getattr(t,'id',None) in('PR','LP') for t in n.targets)]
    dec=types.ModuleType('dec'); dec.__dict__['np']=np
    exec(compile(ast.Module(body=keep,type_ignores=[]),'cdec6','exec'),dec.__dict__)
    rules=load('old/dev/phrasing/cue_rules.py','cue_rules_old')
else:
    sys.path.insert(0,'out/dj_library_analysis')
    from lib.cues import cue_predictor as dec, cue_rules as rules
rng=np.random.default_rng(1); out=[]
for i in range(40):
    nb=int(rng.integers(40,140)); ps=rng.random(nb+1); pe=rng.random(nb+1)
    r=dec.decode(ps,pe,nb) if mode=='new' else dec.decode(ps,pe,nb,dict(s0=0.0,e0=-1.0,len=dec.LP,single=-3.0,gap=0.15,b16=0.0)); out.append([None if x is None else int(x) for x in r])
    D,e1,H,e2=r
    try: out.append(json.loads(json.dumps(rules.derive(D,e1,H,e2,None,None),default=str)))
    except Exception as e: out.append(repr(e))
json.dump(out,open(sys.argv[2],'w'),sort_keys=True,default=str)
