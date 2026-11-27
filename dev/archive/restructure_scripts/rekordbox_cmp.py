"""usage: python rekordbox_cmp.py ROOT out.json  - ground_truth maths + describe/collect/write_md/export with fake rows, ANLZ helpers, cue_snapping, track_selection."""
import sys,json,tempfile,struct,random
root,outp=sys.argv[1:3]; sys.path.insert(0,root)
from unittest.mock import MagicMock
for m in ['pyrekordbox','pyrekordbox.masterdb','pyrekordbox.db6','pyrekordbox.anlz','sqlalchemy','sqlalchemy.orm']: sys.modules.setdefault(m,MagicMock())
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace as NS
from lib.rekordbox import ground_truth as gt, anlz_files, cue_snapping, track_selection, database as dbm
rnd=random.Random(5); out=[]
for i in range(30):
    bpm=rnd.choice([128,140,150,174.3]); per=60000/bpm; a=rnd.random()*500
    hot=[round(a+per*4*k+rnd.random()*0.6) for k in sorted(rnd.sample(range(1,60),rnd.randint(1,6)))]
    mem=[round(a+per*k+rnd.random()*0.6) for k in sorted(rnd.sample(range(1,200),rnd.randint(0,8)))]
    g=gt.ground_truth(hot,mem,rnd.choice([None,bpm,bpm*1.01]),rnd.choice([0.05,0.3])); out.append(g)
    beats=[((k%4)+1,int(bpm*100),int(a+per/1*k/1+rnd.random()*3)) for k in range(120)]
    out.append(gt.compare_grid(beats,g)); out.append(gt.percentile([rnd.random() for _ in range(rnd.randint(2,30))],rnd.random()))
    out.append(gt.fit_lattice(hot+mem,per)); out.append(gt.linfit([0,1,2,3.0],[1,5,9,13.5])); out.append(gt.snap_fit([10,20,31],[0,1,2],10))
    out.append(gt.format_one_decimal(rnd.choice([None,1.234])) if hasattr(gt,'format_one_decimal') else gt.f1(rnd.choice([None,1.234])))
    out.append(gt.safe_name('a<b>:c/d|e?*'+str(i),rnd.choice([5,80])))
# ANLZ file
def tag(t,body): return t+struct.pack('>II',12,12+len(body))+body
def pqtz(beats): return b'PQTZ'+struct.pack('>II',24,24+8*len(beats))+b'\0'*8+struct.pack('>I',len(beats))+b''.join(struct.pack('>HHI',*b) for b in beats)
def pco2(n):
    ent=b''.join(b'PCPT'+struct.pack('>II',12,56)+b'\0'*8+struct.pack('>I',1000+437*k)+struct.pack('>I',0xFFFFFFFF if k%2 else 1300+437*k)+b'\0'*28 for k in range(n))
    return b'PCO2'+struct.pack('>II',20,20+len(ent))+b'\0'*4+struct.pack('>H',n)+b'\0\0'+ent
beats=[((k%4)+1,14000,int(1000+k*428.57)) for k in range(50)]
body=pqtz(beats)+pco2(4)
data=b'PMAI'+struct.pack('>II',16,16+len(body))+b'\0'*4+body
out.append(list(anlz_files.iter_tags(data))); out.append(anlz_files.read_pqtz(data)); out.append(anlz_files.check_structure(data))
nb=[(1,12000,500+k*500) for k in range(40)]; out.append(anlz_files.roundtrip_ok(data,nb)); out.append(anlz_files.set_pqtz(data,nb).hex()[:4000])
out.append(list(anlz_files.cue_entries(data,'PCO2',len(pqtz(beats))+16,20)))
out.append(cue_snapping.beats_from_dat(data)); bt=cue_snapping.beats_from_dat(data)
for t in [0,999,1000,1200,5000,99999]: out.append(cue_snapping.snap(t,bt,rnd.choice([10,300])))
for m in (10,300): r=cue_snapping.snap_anlz(data,bt,m); out.append([r[0].hex()[:4000],r[1]])
# selection
class Row:
    def __init__(s,i,c,t): s.ID=i;s.created_at=c;s.FolderPath=f'/x/{t}.wav';s.Title=t;s.rb_local_deleted=False
rows=[Row(str(i),datetime(2026,11,1+i%15,i%24),f'song {i}') for i in range(30)]
class Q:
    def __init__(s,r): s.r=r
    def all(s): return s.r
class DB:
    def query(s,m): return Q(rows)
for ns in [NS(playlist=None,names='song 1',date_from=None,date_to=None,since_hours=1),NS(playlist=None,names=None,date_from='2026-11-03',date_to='2026-11-05',since_hours=1),NS(playlist=None,names=None,date_from=None,date_to=None,since_hours=24*400)]:
    out.append([r.ID for r in track_selection.select(DB(),ns,gt,None)] if False else [r.ID for r in track_selection.select(DB(),ns,NS(playlist_rows=lambda d,p:([],[])),NS)]); out.append(track_selection.describe(ns))
out.append(str(track_selection.added_at(rows[3])))
# database helpers
out.append(dbm.parse_smpb(' 00000000 00000840 000001CA 0000000000A1B2C3')); out.append(dbm.frame_of(12345)); out.append(dbm.norm_path('A/b'))
share_fn=getattr(dbm,'share_directory_of',None) or dbm.share_dir_of; names=share_fn.__code__.co_varnames; out.append(str(share_fn(NS(),NS(**({'share_directory':None,'database_path':'/a/b.db'} if 'share_directory_of' in share_fn.__name__ else {'share_dir':None,'database_path':'/a/b.db'} if 'database_path' in str(share_fn.__code__.co_names) else {'share_dir':None,'db':'/a/b.db'})))))
class Fake: AnalysisDataPath='/PIONEER/USBANLZ/ab/cd/ANLZ0000.DAT'
sh=Path(tempfile.mkdtemp()); (sh/'PIONEER/USBANLZ/ab/cd').mkdir(parents=True)
for e in ('DAT','EXT'): (sh/f'PIONEER/USBANLZ/ab/cd/ANLZ0000.{e}').write_bytes(b'x')
out.append(sorted((k,v.name) for k,v in dbm.anlz_files(sh,Fake).items()))
# collect/describe/write_md/export with fake rows
d=Path(tempfile.mkdtemp()); (d/'t.wav').write_bytes(b'abc'); (sh/'PIONEER/USBANLZ/ab/cd/ANLZ0000.DAT').write_bytes(data)
row=NS(FolderPath=str(d/'t.wav'),ID=7,Title='T',BPM=14000,Length=100,SampleRate=44100,BitRate=1411,FileType=11,AnalysisDataPath='/PIONEER/USBANLZ/ab/cd/ANLZ0000.DAT',Artist=NS(Name='A'),ArtistName='A',rb_local_deleted=False)
cues=[NS(rb_local_deleted=False,InMsec=1000+k*1700,OutMsec=-1 if k%2 else 5000,Kind=k%4,Comment='c%d'%k) for k in range(6)]
class QC:
    def filter(s,*a): return s
    def all(s): return cues
class DBC:
    def query(s,m): return QC()
gt.DjmdCue=NS(ContentID=NS(__eq__=lambda s,o:True)) if False else MagicMock()
info=gt.collect(DBC(),sh,row); out.append(json.loads(json.dumps({k:v for k,v in info.items() if k!='row'},default=str)))
desc=gt.describe(info,0.3); out.append(json.loads(json.dumps(desc,default=str)))
o=Path(tempfile.mkdtemp()); gt.export(info,desc,o/'f','tag',True); out.append(sorted(p.name for p in (o/'f').iterdir())); out.append((o/'f/ground_truth.md').read_text()); out.append((o/'f/ground_truth.json').read_text())
Path(outp).write_text(json.dumps(out,default=str,indent=0))
print('ok',len(out))
