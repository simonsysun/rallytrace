"""Round-five protocol. No detector can see the labels, IDs or the opposing output."""
import csv,json,time,hashlib
from pathlib import Path
import numpy as np

F = Path(__file__).resolve().parent

def specs():
    q=json.loads((F/'inventory.json').read_text())
    assert len(q)==len(set(tuple(v[:3]) for v in q))==146
    assert sum(z[5] for z in q)==69092
    assert {z[1] for z in q}=={'match'+str(i) for i in range(1,24)}
    assert all(z[0]=='Professional' and z[6:8]==[1280,720] and z[8]>=z[5]>0 and z[10]==0 for z in q)
    return q

def valid(x,n):
    assert x.shape==(n,2) and np.isfinite(x).all() and (x>=0).all() and (x<=[512,288]).all()

def classes(y,p,r=4):
    visible=y.any(1)
    call=p.any(1)
    d=np.linalg.norm(p.astype(float)-y.astype(float),axis=1)
    hit=visible & call & (d<=r)
    return np.column_stack((hit,visible&call&~hit,~visible&call,visible&~call,~visible&~call))

def masks(y,vis):
    turns=np.zeros(len(y),bool)
    clean=(vis>0)&(vis!=3)
    v=np.diff(y,axis=0)
    s=np.linalg.norm(v,axis=1)
    assert np.isfinite(v).all()
    active=clean[2:]&clean[1:-1]&clean[:-2]&(s[1:]>=3)&(s[:-1]>=3)
    turns[2:]=active & ((v[1:]*v[:-1]).sum(1)<=.5*s[1:]*s[:-1])
    straight=np.zeros(len(y),bool)
    straight[2:]=active&~turns[2:]
    return turns,straight

def tally(y,p,vis):
    valid(p,len(y))
    a=classes(y,p)
    h=classes(y,p,2)[:,0]
    t,s=masks(y,vis)
    return np.array([*a.sum(0),h.sum(),t.sum(),a[t,0].sum(),a[t,3].sum(),s.sum(),a[s,0].sum()],int)

def metric(count):
    h,w,e,m,d,h2,n,q,u,g,f=np.moveaxis(count,-1,0)
    def ratio(x,y):return 100*x/np.maximum(y,1)
    return np.stack((ratio(2*h,2*(h+w)+e+m),ratio(2*h2,2*(h+w)+e+m),ratio(q,n),ratio(e,d+e),ratio(u,n),ratio(f,g)),axis=-1)

def tests():
    y=np.array([[2,4],[5,4],[5,10],[0,0],[0,0]],float)
    p=np.array([[6,4],[5,9],[0,0],[5,8],[0,0]],float)
    v=np.array([1,1,1,0,0])
    a=tally(y,p,v)
    assert a.tolist()==[1,1,1,1,1,0,1,0,1,0,0]
    assert np.allclose(metric(a),[100/3,0,0,50,100,0])
    assert not masks(y,np.array([1,3,1,0,0]))[0].any()
    assert metric(tally(y,np.zeros_like(y),v))[0]==0
    assert metric(tally(y,np.roll(y,1,axis=0),v))[0]<100
    assert metric(tally(y,y,v))[0]==100
    assert not masks(y[:2],v[:2])[0].any()

if __name__=='__main__':
    tests()
    print(len(specs()),'clips. Angle, radius, count and shifted-guess controls passed.')
