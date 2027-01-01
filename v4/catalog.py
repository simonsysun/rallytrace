"""Inventory and data decoding only. No detector or predictions."""
import os,sys,io,zipfile,json,csv,collections,cv2 as cv,numpy as np,subprocess,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).parent
from storage import root
B=root()
cv.setNumThreads(1)
def verify():
    assert root()==B
def catalog():
    verify()
    for s in ('tennis','badminton'):
        with zipfile.ZipFile(B/(s+'.zip')) as z:
            for name in sorted(z.namelist()):
                if not name.endswith('.csv') or name.startswith('Professional/'):continue
                group,m,c,_=name.split('/')
                with z.open(name) as f: rows=list(csv.reader(io.TextIOWrapper(f)))[1:]
                assert all(int(x[0].split('.')[0])==i for i,x in enumerate(rows))
                if s=='tennis':
                    stream=name[:-len('Label.csv')]
                    assert all(stream+f'{i:04d}.jpg' in z.NameToInfo for i in range(len(rows)))
                else:
                    c=Path(name).name[:-len('_ball.csv')]
                    stream=name.replace('csv/','video/').replace('_ball.csv','.mp4')
                    assert stream in z.NameToInfo
                yield (s if s=='tennis' else group,m,c,name,stream,len(rows))
    for k in [1,2,3,5]:
        name=f'game_{k}'
        with zipfile.ZipFile(B/(name+'.zip')) as z:
            ids=list(map(int,json.loads(z.read('ball_markup.json'))))
            assert len(ids)==len(set(ids))
        yield ('tabletennis',name,'full',name+'.zip',name+'.mp4',len(ids))
def ids_of(item):
    if item[0]!='tabletennis':return np.arange(item[-1])
    with zipfile.ZipFile(B/item[3]) as z:
        return np.array(sorted(map(int,json.loads(z.read('ball_markup.json')))))
def unique_dict(pairs):
    parsed=dict(pairs)
    assert len(parsed)==len(pairs)
    return parsed
def read_points(item):
    group,m,c,name,stream,n=item
    if group=='tabletennis':
        with zipfile.ZipFile(B/name) as z:
            rows=json.loads(z.read('ball_markup.json'),object_pairs_hook=unique_dict)
            assert len(rows)==n
            for j,p in sorted(rows.items(),key=lambda a:int(a[0])):
                x,y=p['x'],p['y']
                yield int(j),int(min(x,y)>=0),x,y
    else:
        with zipfile.ZipFile(B/('tennis.zip' if group=='tennis' else 'badminton.zip')) as z:
            with z.open(name) as f: rows=list(csv.reader(io.TextIOWrapper(f)))[1:]
            assert len(rows)==n
            for j,r in enumerate(rows):
                assert int(r[0].split('.')[0])==j
                assert not int(r[1]) or (r[2].strip() and r[3].strip())
                yield j,int(r[1]),float(r[2] or 0),float(r[3] or 0)
def movie(item,for_cache=False):
    group,m,c,name,stream,n=item
    if group=='tennis':return None
    if group=='tabletennis':return B/stream
    p=B/'movies'/(group+'-'+m+'-'+c+'.mp4')
    if for_cache and not p.exists():
        p.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(B/'badminton.zip') as z:p.write_bytes(z.read(stream))
    return p
def inspect(item):
    from storage import root
    assert root()==B
    group,m,c,name,stream,n=item
    p=movie(item,True)
    if p is None:
        with zipfile.ZipFile(B/'tennis.zip') as z:
            f=cv.imdecode(np.frombuffer(z.read(stream+'0000.jpg'),np.uint8),1)
            h,w=f.shape[:2]
            total=n;fps=30
    else:
        cap=cv.VideoCapture(str(p),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
        assert cap.isOpened(),p
        w,h,total=[int(cap.get(i)) for i in (3,4,7)];fps=cap.get(5);cap.release()
    ids=ids_of(item)
    assert w>0 and h>0 and min(ids)>=0 and max(ids)<total and len(ids)==n
    malformed=[]
    try:
        for j,v,x,y in read_points(item):
            if v not in range(4) or (v and not (0<=x<=w and 0<=y<=h and (x or y))):
                malformed.append(j)
    except Exception as e:
        print('schema',group,m,c,type(e).__name__,flush=True)
        raise
    return [*item,int(w),int(h),total,round(fps,3),len(malformed)]
