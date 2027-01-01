"""Print the complete paired report from per-match integer counts. NumPy only."""
from pathlib import Path
import numpy as np
import csv,sys

arms=('v4','v5','clutter','departure','fixed','matched','net50','net20')
fields='hit wrong empty miss silent hit2 turns turn_hit turn_miss straight straight_hit'.split()
stats='F1@4 F1@2 turn_hit empty_fpr turn_miss straight_hit'.split()

def metric(count):
    h,w,e,m,d,h2,n,q,u,g,f=np.moveaxis(count,-1,0)
    def ratio(x,y):return 100*x/np.maximum(y,1)
    return np.stack((ratio(2*h,2*(h+w)+e+m),ratio(2*h2,2*(h+w)+e+m),ratio(q,n),ratio(e,d+e),ratio(u,n),ratio(f,g)),axis=-1)

def compare(a):
    # One index matrix shared across all methods, resampling entire matches.
    n=len(a)
    boot=np.random.default_rng(404).integers(0,n,(10000,n))
    weights=np.stack([(boot==i).sum(1) for i in range(n)],axis=1)
    count=a.sum(0)
    point=metric(count)
    draw=metric((weights@a.reshape(n,-1)).reshape(-1,*a.shape[1:]))
    print('matches',n,'rows',count[0,:5].sum(),'turns',count[0,6],'empty',count[0,[2,4]].sum(),'straight',count[0,9])
    print('arm',*stats,'calls')
    for k,x,v in zip(arms,point,count):
        print(k,*[f'{q:.4f}' for q in x],sum(v[:3]))
    for ref in (0,2,3,4,5,6,7):
        delta=point[1]-point[ref]
        ci=np.percentile(draw[:,1]-draw[:,ref],[2.5,97.5],axis=0)
        print('v5 minus',arms[ref],*[f'{z:+.4f}[{l:+.4f},{u:+.4f}]' for z,l,u in zip(delta,*ci)])
        if ref==0:
            print('upgrade',bool(ci[0,0]>0 and delta[2]>0 and delta[3]<=0 and delta[1]>=-.25),'turn lower positive',bool(ci[0,2]>0))

def read(path):
    with path.open() as f:rows=list(csv.DictReader(f))
    matches=['match'+str(i) for i in range(1,24)]
    data={(q['match'],q['arm']):[int(q[f]) for f in fields] for q in rows}
    assert len(rows)==len(data)==23*len(arms)
    a=np.array([[data[k,s] for s in arms] for k in matches])
    assert np.all(a>=0)
    for js in [[0,1,3],[2,4],[6],[9]]:
        z=a[:,:,js].sum(-1)
        assert (z==z[:,:1]).all()
    assert a[:,0,:5].sum()==69092
    assert a[:,1,:3].sum()==a[:,5,:3].sum()
    assert (a[:,:,5]<=a[:,:,0]).all()
    for omit in [[],[4],[1,2,3,4,5,13,18,21,23]]:
        print('omit',omit)
        compare(a[[i not in omit for i in range(1,24)]])
if __name__=='__main__':
    read(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('counts.csv'))
