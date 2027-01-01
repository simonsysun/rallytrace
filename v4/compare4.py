"""Frozen offline benchmark. No outcomes printed during prediction."""
from catalog import B,D,verify as mount_ok
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from score import check,counts,metrics
from policy import Policy
from network import Tracker
import csv, time, json, sys, hashlib, os, torch
import cv2 as cv
import numpy as np
if not __debug__: raise RuntimeError('Assertions must be on')
cv.setNumThreads(1)
root=B
V=D
A=D/'observed'
methods=('v3','v4','net')
conditions=('tennis','Test','Amateur','tabletennis')
totals=(19835,12656,9466,38924)
def inventory():
    rows=json.loads((D/'full.json').read_text())
    assert len({tuple(s[:3]) for s in rows})==len(rows)==154
    assert tuple(sum(i[5] for i in rows if i[0]==s) for s in conditions)==totals
    assert all(i[-1]==0 and i[6:8] in ([1280,720],[1920,1080]) for i in rows)
    return rows
def valid(p):
    assert np.isfinite(p).all() and p.shape[-1]==2 and (p>=0).all() and (p<=[512,288]).all()
def verify_run():
    check()
    gt=np.array([[7,8],[2,4],[8,8],[0,0],[0,0]],float)
    xy=np.array([[11,8],[6,5],[0,0],[1,2],[0,0]],float)
    assert np.array_equal(counts(gt,xy,4),[1]*5)
    assert np.array_equal(counts(gt,xy,2),[0,2,1,1,1])
    assert metrics(counts(gt,xy))[-1]==1/3
    assert metrics(counts(gt,np.zeros_like(gt)))[-1]==0
    assert metrics(counts(gt,np.roll(gt,1,axis=0)))[-1]<1
def shared(block,positions,med):
    assert block.dtype==np.uint16 and med.shape==(288,512,3)
    x=np.empty((len(positions),5,288,512,3),np.float32)
    x[:,0]=med
    for a,k in zip(x,positions,strict=True):
        for i,j in enumerate(k,1):a[i]=block[j]
    x[:,1:]*=1/64
    return x
def batches(spec):
    tag='-'.join(spec[:3])
    mount_ok()
    folder=B/'frames'
    file=folder/(tag+'.npz')
    with np.load(file) as z:ids,select,med,digest=(z[k] for k in ('ids','frames','med','digest'))
    assert len(ids)==spec[5] and (np.diff(ids)>0).all() and ids.min()>=0 and ids.max()<spec[8]
    block=np.load(folder/(tag+'.npy'),mmap_mode='r')
    assert block.shape==(len(select),288,512,3)
    take=np.maximum(0,ids[:,None]+np.arange(-3,1))
    assert np.array_equal(select,np.unique(take))
    pos=np.searchsorted(select,take)
    h=hashlib.sha256()
    stop=0
    for k in range(0,len(ids),8):
        jj=pos[k:k+8]
        end=int(jj[-1,-1])+1
        h.update(block[stop:end].data)
        stop=end
        yield ids[k:k+8],shared(block,jj,med)
    h.update(med.data)
    assert h.hexdigest()==digest.item() and stop==len(select),tag
def overlap(jobs):
    with ThreadPoolExecutor(1) as pre:
        it=iter(jobs)
        future=pre.submit(next,it,None)
        while (a:=future.result()) is not None:
            future=pre.submit(next,it,None)
            yield a
def policies():
    return (Policy(V/'third.so').predict,Policy(D/'fourth.so').predict,Tracker(root/'balltrack_best.pth','cuda').predict)
def make_calls(fns,x,pool):
    assert x.dtype==np.float32 and x.flags.c_contiguous and x.shape[1:]==(5,288,512,3)
    a,b,n=fns
    pending=[pool.submit(lambda z:(a(z),b(z)),u) for u in x]
    y=n(x)
    z=np.concatenate([np.array([f.result() for f in pending]),y[:,None]],1)
    assert z.shape==(len(x),3,2)
    valid(z)
    return z
def write_predictions():
    verify_run()
    rows=inventory()
    A.mkdir(exist_ok=False)
    start=time.monotonic()
    print('torch',torch.__version__,torch.cuda.get_device_name(),torch.backends.cudnn.allow_tf32,flush=True)
    models=policies()
    center=Policy(D/'center.so').predict
    aux=D/'only-center'
    aux.mkdir(exist_ok=False)
    total=0
    with ThreadPoolExecutor(4) as pool:
        for j,spec in enumerate(rows):
            dest=A/('-'.join(spec[:3])+'.csv')
            n=0
            with dest.open('x') as stream,(aux/dest.name).open('x') as f:
                w=csv.writer(stream).writerow
                emit=csv.writer(f).writerow
                for ids,x in overlap(batches(spec)):
                    pending=[pool.submit(center,im) for im in x]
                    pts=make_calls(models,x,pool)
                    extra=np.array([z.result() for z in pending])
                    valid(extra)
                    assert np.array_equal(extra.any(1),pts[:,0].any(1))
                    for i,v in zip(ids,extra,strict=True):emit([int(i),*map(float,v)])
                    for i,v in zip(ids,pts,strict=True):w([int(i),*map(float,v.flat)])
                    n+=len(ids)
                    if n and n%2000==0:print('in clip',j,n,round(time.monotonic()-start,2),flush=True)
            assert n==spec[5]
            total+=n
            print('complete',j+1,'/'.join(spec[:3]),n,total,round(time.monotonic()-start,2),flush=True)
    assert total==sum(totals)
    (A/'predictions.complete').write_text(str(total))
def smoke():
    verify_run()
    assert sum(z[5] for z in inventory())==80881
    block=np.arange(6*288*512*3,dtype='u2').reshape(6,288,512,3)%16000
    bg=np.full((288,512,3),23,np.uint8)
    q=shared(block,np.array([[0,0,0,0],[0,1,2,3],[2,3,4,5]]),bg)
    assert (q[:,0]==23).all() and (q[0,1:]==block[0]/64).all() and (q[2,1:]==block[2:]/64).all()
    for name in [V/'third.so',D/'fourth.so']:
        fn=Policy(name).predict
        v=np.full((5,288,512,3),60,'f')
        assert (fn(v)==0).all()
        for t in range(1,5):v[t,136:139,135+10*t:138+10*t]=245
        a=v.copy()
        assert np.linalg.norm(fn(v)-[176,137])<=4 and np.array_equal(a,v)
    print('inventory, score, left padding, no ball, isolated moving spot passed')
