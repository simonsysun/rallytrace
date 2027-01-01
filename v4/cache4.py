"""Predictions never see file keys. Quantization is exact for 1280 or 1920 to 512."""
from catalog import *
from storage import root
cv.setNumThreads(1)
def source(spec,needed):
    g,m,c,_,stream,n,w,h,total=spec[:9]
    if g=='tennis':
        with zipfile.ZipFile(B/'tennis.zip') as z:
            for i in range(total):
                if i in needed:yield i,cv.imdecode(np.frombuffer(z.read(stream+f'{i:04d}.jpg'),np.uint8),1)
    else:
        cap=cv.VideoCapture(str(movie(spec[:6])),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,4 if g=='tabletennis' else 1])
        assert cap.isOpened()
        for i in range(total):
            if not cap.grab():raise RuntimeError((g,m,c,i))
            if i in needed:
                ok,f=cap.retrieve()
                assert ok
                yield i,f
        assert not cap.grab()
        cap.release()
def cache(spec):
    path=root()/'frames'
    path.mkdir(exist_ok=True)
    g,m,c,_,stream,n,w,h,total=spec[:9]
    tag='-'.join([g,m,c]); file=path/(tag+'.npy')
    done=path/(tag+'.npz')
    if done.exists():raise FileExistsError(done)
    assert (w,h) in [(1280,720),(1920,1080)] and not file.exists()
    ids=ids_of(spec[:6]); assert ids.min()>=0 and ids.max()<total
    select=np.unique(np.maximum(0,ids[:,None]+np.arange(-3,1)))
    uniform=set(np.linspace(0,total-1,min(total,99),dtype=int))
    include=set(select)
    b=[];p=0;digest=hashlib.sha256()
    with file.open('xb') as f:
        np.lib.format.write_array_header_1_0(f,{'descr':'<u2','fortran_order':False,'shape':(len(select),288,512,3)})
        for i,img in source(spec,uniform|include):
            assert img.shape==(h,w,3)
            if i in uniform:b.append(cv.resize(img,(512,288)))
            if i in include:
                arr=cv.resize(img.astype('f'),(512,288))*64
                x=arr.astype('<u2')
                assert i==select[p] and (p%300!=0 or np.array_equal(arr,x))
                p+=1;f.write(x.data);digest.update(x.data)
    assert len(b)==len(uniform) and p==len(select)
    med=np.median(b,axis=0).astype('uint8')
    assert np.load(file,mmap_mode='r').shape==(p,288,512,3)
    digest.update(med.data)
    np.savez(done,ids=ids,frames=select,med=med,digest=digest.hexdigest())
    print(tag,n,p,digest.hexdigest(),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    start=time.monotonic()
    if sys.argv[1]=='field':
        specs=json.loads((D/'partial.json').read_text());workers=3
    else:
        specs=[inspect(k) for k in list(catalog())[-4:] if k[1] in sys.argv[1:]]
        workers=2
        print('inventory',specs,flush=True)
    with ThreadPoolExecutor(workers) as pool:list(pool.map(cache,specs))
    print('finished',len(specs),sum(x[5] for x in specs),flush=True)
