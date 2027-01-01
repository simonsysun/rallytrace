"""Rebuild RallyTrace or verify the recorded results. No network calls."""
from pathlib import Path
import argparse,csv,subprocess,os,sys,hashlib,json
from collections import defaultdict
import numpy as np
from score import metrics,check
from policy import Policy
here=Path(__file__).resolve().parent
def build():
    for tag in ['third','center','fourth','align']:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',tag+'.cpp','-o',tag+'.so'],check=True)
    detector=Policy(here/'fourth.so')
    image=np.full((5,288,512,3),60,'f')
    assert (detector.predict(image)==0).all()
    for t in range(1,5):image[t,136:139,135+10*t:138+10*t]=245
    xy=detector.predict(image)
    assert np.linalg.norm(xy-[176,137])<=4
    print('Moving target at (176,137), prediction',xy)
def readout():
    check()
    sets=['tennis','Test','Amateur','tabletennis']
    totals=[19835,12656,9466,38924]
    group=defaultdict(list);seen=set()
    with open('tables/transfer.csv') as f:
        for t in csv.DictReader(f):
            key=tuple(t[x] for x in ['group','radius','method','match'])
            assert key not in seen
            seen.add(key)
            group[key[:-1]].append([int(t[k]) for k in 'hit wrong false_alarm miss silent'.split()])
    for rad in ['4','2']:
        print('F1 at',rad,'px    V3      V4      NN')
        for s,n in zip(sets,totals):
            a=np.array([group[s,rad,k] for k in ('v3','v4','net')])
            assert (a>=0).all() and (a.sum((1,2))==n).all()
            print(f'{s:12}',*(f'{x:7.2f}' for x in 100*metrics(a.sum(1))[:,2]))
    with open('tables/speed.csv') as f:rows=list(csv.DictReader(f))
    for tag in ['v3','v4','net','amp']:
        ns=[int(r['ns']) for r in rows if r['method']==tag]
        assert len(ns)==120
        print(tag,'median and p95 (ms)',np.round(np.percentile(ns,[50,95])/1e6,4))
    with open('tables/cuts.csv') as f:
        records=list(csv.reader(f))[1:]
    assert [(int(i),float(c)) for i,c,*_ in records]==[(i,j/10) for i in range(1,4) for j in range(1,10)]
    totals=np.array([line[2:] for line in records],int).reshape(3,9,3)
    def f1(v):
        return 200*v[...,0]/(v[...,1]+v[...,2])
    chosen=[]
    for i in range(3):
        scores=f1(totals.sum(0)-totals[i])
        chosen.append(min(range(9),key=lambda j:(-scores[j],abs(j-4),j)))
    print('Amateur, post-hoc thresholds', (np.array(chosen)+1)/10,
          'F1 at 4px',round(f1(totals[np.arange(3),chosen].sum(0)),4))
    for file in ['gpu_run','real_timing']:
        with open('tables/'+file+'.csv') as f:
            rows=list(csv.DictReader(f))
        by=defaultdict(list)
        for row in rows:
            by[row.get('device') or row['method']].append(int(row['ns']))
        for tag,values in by.items():
            if file=='gpu_run':
                assert len(values)==120
                print('HL',tag,'single median ms',round(np.median(values)/1e6,4))
            else:
                assert len(values)==3
                print(tag,'MP4 median seconds',round(np.median(values)/1e9,4))
def verify_sources():
    from storage import root
    b=root()
    for line in Path('sources.sha').read_text().splitlines():
        tag,digest,name=line.split()
        if tag!='done':name=tag+'.zip'
        with (b/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
        print(name,'ok',flush=True)
def prepare():
    from catalog import catalog,inspect
    from storage import root
    import cache4, time
    verify_sources()
    assert not (root()/'frames').exists(),'Use a fresh frames directory'
    specs=[inspect(s) for s in catalog()]
    assert specs==json.loads(Path('full.json').read_text())
    cache4.start=time.monotonic()
    for s in specs:cache4.cache(s)
def evaluate():
    from compare4 import smoke,write_predictions
    from score4 import join,summarize
    from check_center import center_only
    smoke();write_predictions();join();summarize(here/'raw.csv');center_only()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    os.chdir(here)
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['build','readout','prepare','evaluate','camera'])
    a=p.parse_args().task
    if a=='camera':
        from camera import run,result
        run();result()
    else:globals()[a]()
