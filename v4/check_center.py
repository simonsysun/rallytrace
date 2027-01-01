from score4 import *
def center_only():
    calls={}
    for spec in inventory():
        with (D/'only-center'/('-'.join(spec[:3])+'.csv')).open() as f:
            for i,x,y in csv.reader(f):
                key=(*spec[:3],i)
                assert key not in calls
                calls[key]=[float(x),float(y)]
    rows=defaultdict(list)
    with (D/'raw.csv').open() as f:
        for t in list(csv.reader(f))[1:]:
            a=calls.pop(tuple(t[:4]))
            r=list(map(float,t[5:]))
            assert any(r[2:4])==any(a)
            rows[t[0]].append([*r[:4],*a,*r[4:]])
    assert not calls
    for s in conditions:
        y,*pts=np.array(rows[s]).reshape(-1,5,2).transpose(1,0,2)
        print(s,'v3 center v4 net')
        for r in [4,2]:print(r,np.round([metrics(counts(y,x,r))[-1]*100 for x in pts],4))
if __name__=='__main__':center_only()
