"""Predeclared paired diagnostic. Measure real image motion separately from correction."""
from compare4 import *
import ctypes as ct
estimate=ct.CDLL(str(V/'align.so')).align
estimate.argtypes=[ct.c_void_p]*3
estimate.restype=None
def correction(x):
    begin=time.perf_counter_ns()
    z=np.zeros((3,2),'i')
    for t in range(3):estimate(x[4].ctypes.data,x[1+t].ctypes.data,z[t].ctypes.data)
    y=x.copy()
    for t,(dx,dy) in enumerate(z,1):
        if dx or dy:y[t]=cv.copyMakeBorder(x[t],8,8,8,8,cv.BORDER_REFLECT_101)[8+dy:296+dy,8+dx:520+dx]
    return y,z,time.perf_counter_ns()-begin
def flow(x):
    a,b=[np.uint8(x[k,:,:,1]) for k in (1,4)]
    p=cv.goodFeaturesToTrack(a,150,.015,12)
    if p is None or len(p)<24:return 'unclear'
    q,s,e=cv.calcOpticalFlowPyrLK(a,b,p,None,winSize=(17,17),maxLevel=2)
    good=(s.ravel()==1)&(e.ravel()<22)
    d=(q-p)[good,0,:]
    if len(d)<24:return 'unclear'
    med=np.median(d,axis=0)
    if np.mean(np.linalg.norm(d-med,axis=1)<1.5)<.6:return 'unclear'
    return 'moving' if np.linalg.norm(med)>=1.5 else 'stable'
def smoke():
    im=np.random.default_rng(22).uniform(20,220,(288,512,3)).astype('f')
    x=np.stack([im]*5)
    assert flow(x)=='stable' and not correction(x)[1].any()
    for t in range(1,4):x[t]=np.roll(im,2*(4-t),axis=1)
    y,z,ns=correction(x)
    assert flow(x)=='moving' and np.array_equal(y[1:4,:,10:-10],np.stack([im[:,10:-10]]*3))
    assert np.array_equal(y[4],x[4]) and np.array_equal(y[0],x[0])
    print('stable and pan control passed')
def run():
    smoke();mount_ok()
    assert (A/'predictions.complete').exists()
    fns=policies()
    with (D/'camera.csv').open('x') as stream,ThreadPoolExecutor(4) as pool:
        w=csv.writer(stream).writerow
        w('group match clip frame state changed ns v3x v3y v4x v4y nnx nny'.split())
        for s in inventory():
            if s[0]=='tabletennis':continue
            tag='-'.join(s[:3])
            with (A/(tag+'.csv')).open() as f:raw={int(r[0]):np.array(r[1:],float) for r in csv.reader(f)}
            with np.load(B/'frames'/(tag+'.npz')) as z:med,ids,sel=[z[n] for n in ('med','ids','frames')]
            block=np.load(B/'frames'/(tag+'.npy'),mmap_mode='r')
            for i in ids[::10]:
                jj=np.searchsorted(sel,np.maximum(0,i+np.arange(-3,1)))
                x=shared(block,jj[None],med)[0]
                state=flow(x)
                y,sh,ns=correction(x)
                xy=make_calls(fns,y[None],pool)[0].ravel() if sh.any() else raw[i]
                w([*s[:3],i,state,int(sh.any()),ns,*xy])
    print('camera complete')
def result():
    with (D/'raw.csv').open() as f:a={tuple(t[:4]):np.array(t[5:],float) for t in list(csv.reader(f))[1:]}
    with (D/'camera.csv').open() as f:b=list(csv.reader(f))[1:]
    assert {tuple(t[:4]) for t in b}=={(*s[:3],str(i)) for s in inventory() if s[0]!='tabletennis' for i in range(0,s[5],10)}
    assert len(b)==len({tuple(t[:4]) for t in b})
    for g in conditions[:3]:
        for k in ['all','moving','stable','unclear']:
            q=[r for r in b if r[0]==g and (k=='all' or r[4]==k)]
            if not q:continue
            p=np.array([np.r_[a[tuple(r[:4])],np.array(r[7:],float)] for r in q])
            scores=[100*metrics(counts(p[:,:2],p[:,j:j+2]))[-1] for j in range(2,14,2)]
            print(g,k,len(q),sum(int(r[5]) for r in q),np.round(scores,3))
if __name__=='__main__':
    {'smoke':smoke,'run':run,'result':result}[sys.argv[1]]()
