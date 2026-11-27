# Usage: generate wavs (see build recipe in restructuring_handoff.md: 140/174/150 bpm kick+snare+hat tracks), then `python run.py old <old bundle dir> old.json` and `python run.py new <project root> new.json`; cmp the two json files.
import sys,json,tempfile,time
mode,root=sys.argv[1],sys.argv[2]
sys.path.insert(0,root)
if mode=='new':
    from lib.beatgrid import track_job as TJ
else:
    import track_job as TJ
out={}
for name,bpm in (('a140',140.0),('b174',174.0),('c150',150.0)):
    d=tempfile.mkdtemp()
    ev,secs=TJ.detect(d,f'/home/claude/work/syn/{name}.wav',name,bpm)
    out[name]=[{k:v for k,v in s.items() if isinstance(v,(int,float,str,bool,type(None)))} for s in secs]
    out[name+'_n']={k:(len(v) if hasattr(v,'__len__') else v) for k,v in ev.items() if k in('kick','snare','kicks','snares')}
json.dump(out,open(sys.argv[3],'w'),sort_keys=True,indent=0,default=str)
