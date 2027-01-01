from collections import defaultdict,Counter
from pathlib import Path
import csv,numpy as np
D=Path(__file__).parent
def bins(frames):
    seq=sorted(frames); v=np.array([frames[i] for i in seq])
    j=np.array(seq)
    y,prev,cur,nn=v[:,1:].reshape(len(v),4,2).transpose(1,0,2)
    visible=(v[:,0]>0)&(v[:,0]!=3)
    def lag(x):return np.roll(x,1,axis=0)
    motion=y-lag(y);speed=np.linalg.norm(motion,axis=1)
    pair=visible&lag(visible)&(j-lag(j)==1)
    tri=pair&lag(pair)&(speed>=3)&(lag(speed)>=3)
    turn=(motion*lag(motion)).sum(1)<=.5*speed*lag(speed)
    hits=np.stack([m.any(1)&(np.linalg.norm(m-y,axis=1)<=4) for m in (prev,cur,nn)],1)
    assert np.all(~tri|pair)
    def row(mask):
        return np.array([mask.sum(),*hits[mask].sum(0),sum(mask&~cur.any(1)),sum(mask&~nn.any(1))],int)
    z=np.digitize(speed,[1,3,8,16,32])
    out=np.stack([row(pair&(z==k)) for k in range(6)]+[row(tri&~turn),row(tri&turn)])
    assert out[:6,0].sum()==pair.sum()
    return out
def smoke():
    def row(x,y):return np.array([1,*([x,y]*4)])
    a=bins({0:row(4,3),1:row(8,3),2:row(8,11),4:row(9,11),5:row(9,11)})
    assert a[:6,0].sum()==3 and a[0,0]==1 and a[7,0]==1 and a[6,0]==0 and a[:,1].sum()==4
    print('gap, still point and right angle passed')
def main():
    smoke()
    clips=defaultdict(dict)
    with (D/'raw.csv').open() as f:
        for g,m,c,i,*data in list(csv.reader(f))[1:]:
            assert int(i) not in clips[g,m,c]
            clips[g,m,c][int(i)]=list(map(float,data))
    assert sum(map(len,clips.values()))==80881
    games=defaultdict(lambda:np.zeros((8,6),int))
    for (g,m,c),d in clips.items():games[g,m]+=bins(d)
    with (D/'motion-counts.csv').open('x') as f:
        w=csv.writer(f).writerow;w('source match bin N v3_hits v4_hits net_hits v4_no_call net_no_call'.split())
        for (g,m),a in sorted(games.items()):
            for k,y in enumerate(a):w([g,m,k,*y])
    for group in ['tennis','Test','Amateur','tabletennis']:
        print(group)
        a=np.stack([v for (g,m),v in games.items() if g==group])
        v=a.sum(0)
        for k,name in enumerate(['0-1','1-3','3-8','8-16','16-32','32+','straight','turn']):
            z=v[k];print(name,z[0],np.round(100*z[1:]/max(1,z[0]),2))
        signs=[]
        for m in a:
            u,t=m[6:]
            if min(t[0],u[0])<20:continue
            signs.append(100*((t[2]-t[3])/t[0]-(u[2]-u[3])/u[0]))
        print('turn minus straighter gap, >=20 in each',np.round(signs,2))
if __name__=='__main__':main()
