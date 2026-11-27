import sys,json
root,outp=sys.argv[1:3]
sys.path.insert(0,root)
import numpy as np
from types import SimpleNamespace as NS
from lib.cues import cue_predictor as dec, cue_rules as rules, cue_export as ce
rng=np.random.default_rng(1); out=[]
for i in range(40):
    nb=int(rng.integers(40,140)); ps=rng.random(nb+1); pe=rng.random(nb+1)
    r=dec.decode(ps,pe,nb); out.append([None if x is None else int(x) for x in r])
    D,e1,H,e2=r
    try: out.append(json.loads(json.dumps(rules.derive(D,e1,H,e2,None,None),default=str)))
    except Exception as e: out.append(repr(e))
    beats=[((k%4)+1,14000,int(1000+k*428.57)) for k in range(80)]
    out.append(dec.grid_info(beats)); out.append(float(dec.bar_ms([b[2] for b in beats],0,rng.random()*10)))
    out.append(ce.beat_position([b[2] for b in beats], float(rng.random()*40000)))
    out.append(ce.grid_summary(beats))
# export_track with fakes
class Q:
    def __init__(s,rows): s.rows=rows
    def filter(s,*a): return s
    def all(s): return s.rows
    def __iter__(s): return iter(s.rows)
class DB:
    def query(s,model): return Q(model.rows)
cues=[NS(rb_local_deleted=False,InMsec=1000+i*7000,OutMsec=-1 if i%2 else 20000,Kind=i%5,Comment='c%d'%i,Color=i,ColorTableIndex=None,ActiveLoop=None,BeatLoopSize=None,CueSize=None) for i in range(5)]
rbmod=NS(DjmdCue=NS(rows=cues,ContentID=1),NONE_LOOP=(-1,),anlz_files=lambda share,r:{'DAT':NS(read_bytes=lambda:b'x')})
beats=[((k%4)+1,14000,int(1000+k*428.57)) for k in range(80)]
femod=NS(read_pqtz=lambda b:beats,artist_of=lambda r:'Art',DjmdPlaylist=NS(rows=[NS(ID=1,Name='P',rb_local_deleted=False)]),DjmdSongPlaylist=NS(rows=[NS(ID=9,PlaylistID=1,ContentID=5,rb_local_deleted=False)]))
r=NS(ID=5,Title='T',FolderPath='/a/b.mp3',Length=200,BPM=14000)
class Col:
    def __eq__(s,o): return s
rbmod.DjmdCue=NS(rows=cues,ContentID=Col())
for c in cues: pass
pm=ce.playlist_map(DB(),femod,rbmod); out.append({str(k):sorted(v) for k,v in pm.items()})
try: out.append(ce.export_track(DB(),'share',r,femod,rbmod,pm))
except Exception as e: out.append(repr(e))
json.dump(out,open(outp,'w'),sort_keys=True,default=str)
