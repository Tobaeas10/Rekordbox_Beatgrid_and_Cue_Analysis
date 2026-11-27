import sys,json,tempfile
mode,root,outp=sys.argv[1:4]
sys.path.insert(0,root)
if mode=='new':
    from lib.beatgrid import track_job as TJ, grid_writer as GW
else:
    import track_job as TJ, write_grid as GW
out={}
for name,bpm in (('a140',140.0),('b174',174.0),('c150',150.0)):
    d=tempfile.mkdtemp()
    ev,secs=TJ.detect(d,f'/home/claude/work/syn/{name}.wav',name,bpm)
    out[name]=[{k:v for k,v in s.items() if isinstance(v,(int,float,str,bool,type(None)))} for s in secs]
    out[name+'_n']={k:(len(v) if hasattr(v,'__len__') else v) for k,v in ev.items() if k in('kick','snare','kicks','snares')}
    d2=tempfile.mkdtemp()
    r=GW.compute_grid(f'/home/claude/work/syn/{name}.wav',None,d2,name,bpm)
    out[name+'_grid']={k:(v if not hasattr(v,'__len__') or isinstance(v,(str,dict,list)) else len(v)) for k,v in r.items()}
json.dump(out,open(outp,'w'),sort_keys=True,indent=0,default=str)
