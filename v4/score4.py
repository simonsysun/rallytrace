"""Join only a complete prediction set and score each source separately."""
from catalog import D,read_points,ids_of,verify as mount_ok
from compare4 import A,totals,conditions,inventory,methods,valid,counts,metrics,verify_run
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import csv,sys
def truth(spec):
    k=spec[:6];w,h=spec[6:8]
    data=list(read_points(k))
    assert len(data)==spec[5] and np.array_equal([i for i,*_ in data],ids_of(k))
    assert all(v in range(4) and np.isfinite([x,y]).all() and (not v or (0<=x<=w and 0<=y<=h and (x or y))) for i,v,x,y in data)
    return {i:(v,x*512/w,y*288/h) if v else (0,0.,0.) for i,v,x,y in data}
def join():
    mount_ok();verify_run()
    specs=inventory()
    assert (A/'predictions.complete').read_text()==str(sum(totals))
    assert {f.stem for f in A.glob('*.csv')}=={'-'.join(k[:3]) for k in specs}
    seen=set()
    with (D/'raw.csv').open('x') as f:
        out=csv.writer(f).writerow
        out('group match clip frame visibility x y v3x v3y v4x v4y nnx nny'.split())
        for spec in specs:
            a=truth(spec)
            with (A/('-'.join(spec[:3])+'.csv')).open() as src:
                for row in csv.reader(src):
                    i=int(row[0]);p=np.array(row[1:],float)
                    valid(p.reshape(3,2))
                    key=(*spec[:3],i)
                    assert key not in seen
                    seen.add(key);out([*key,*a.pop(i),*p])
            assert not a
    assert len(seen)==sum(totals)
def summarize(path,groups=conditions,expected=totals):
    verify_run()
    collect=defaultdict(list)
    with path.open() as f:
        rows=list(csv.reader(f))[1:]
        for g,m,c,i,v,*vals in rows:collect[g,m].append(list(map(float,vals)))
    assert tuple(sum(len(z) for (k,_),z in collect.items() if k==g) for g in groups)==expected
    assert set(k for k,_ in collect)==set(groups)
    with path.with_suffix('.counts.csv').open('x') as dst:
        w=csv.writer(dst).writerow
        w('group match radius method hit wrong false_alarm miss silent'.split())
        for g in groups:
            for r in [4,2]:
                data=[];across=[]
                for s,m in sorted(collect):
                    if s!=g:continue
                    y,*pred=np.array(collect[s,m]).reshape(-1,4,2).transpose(1,0,2)
                    z=np.array([counts(y,p,r) for p in pred])
                    assert np.all(z.sum(axis=1)==len(y))
                    data.append(z)
                    for method,c in zip(methods,z,strict=True):w([s,m,r,method,*c])
                    if r==4:
                        hit=lambda p:y.any(1)&p.any(1)&(np.linalg.norm(p-y,axis=1)<=4)
                        a,b,c=map(hit,pred)
                        across.append([sum(~a&b),sum(a&~b),sum(~b&c),sum(b&~c),sum(~b&c&~pred[1].any(1))])
                z=np.array(data);total=z.sum(0)
                pts=100*metrics(total)[:,2]
                print(g,r,len(z),total[0].sum(),np.round(pts,5))
                if r==4:
                    print('count',total.tolist(),'changes',np.sum(across,axis=0))
                    samples=np.random.default_rng(404).integers(len(z),size=(10000,len(z)))
                    boot=100*metrics(z[samples].sum(axis=1))[:,:,2]
                    for a in [0,2]:
                        diff=pts[1]-pts[a]
                        d=metrics(z)[:,1,2]-metrics(z)[:,a,2]
                        print('v4 minus',methods[a],round(diff,5),'WDL',sum(d>0),sum(d==0),sum(d<0),
                            'descriptive 95',np.round(np.percentile(boot[:,1]-boot[:,a],[2.5,97.5]),5))
def timing():
    with (D/'speed.csv').open() as f:read=list(csv.DictReader(f))
    assert len(read)==480
    for tag in [*methods,'amp']:
        r=[u for u in read if u['method']==tag]
        assert len(r)==120
        print(tag,'ms',np.round(np.percentile([int(u['ns'])*1e-6 for u in r],[50,95]),4))
    coords=lambda tag:[(u['x'],u['y']) for u in read if u['method']==tag]
    print('AMP differs',sum(a!=b for a,b in zip(coords('net'),coords('amp'))))
if __name__=='__main__':
    if sys.argv[1]=='join':join();summarize(D/'raw.csv')
    elif sys.argv[1]=='time':timing()
    else:raise ValueError()
