from score4 import *
with (D/'raw.csv').open() as f:rows=list(csv.reader(f))[1:]
assert len(rows)==sum(totals)
for g in conditions:
    y,a,b,c=np.array([r[5:] for r in rows if r[0]==g],float).reshape(-1,4,2).transpose(1,0,2)
    assert np.array_equal(c,np.rint(c))
    for rad in [4,2]:
        print(g,rad,'v4, rounded, net',np.round([100*metrics(counts(y,k,rad))[-1] for k in [b,np.floor(b+.5),c]],4))
