"""Supplementary stronger operating points for the NN. No edits to the primary protocol."""
from compare4 import *
from network import _center
from score4 import truth
cuts=np.arange(1,10)/10
@torch.inference_mode()
def predict(tracker,x):
    z=torch.from_numpy(x).to(tracker.device,torch.float32)
    z=z.permute(0,1,4,2,3).flatten(1,2)/tracker.scale
    logits=tracker.model(z)[:,-1]
    assert torch.isfinite(logits).all().item()
    prob=logits.sigmoid().cpu().numpy()
    return np.stack([[_center((img>np.float32(cut)).astype('uint8')) for cut in cuts] for img in prob])
def run():
    verify_run()
    tracker=Tracker(root/'balltrack_best.pth','cuda')
    data={}
    out=D/'challenge.npz'
    assert not out.exists()
    for spec in inventory():
        if spec[0]!='Amateur':continue
        tag='-'.join(spec[:3])
        with (A/(tag+'.csv')).open() as f:raw={int(t[0]):list(map(float,t[-2:])) for t in csv.reader(f)}
        tab=[]
        for ids,x in overlap(batches(spec)):
            y=predict(tracker,x)
            assert np.array_equal(y[:,4],[raw.pop(i) for i in ids]),(tag,ids)
            tab.extend(y)
        assert not raw
        print(tag,len(tab),'default identical',flush=True)
        data[tag]=np.array(tab)
    np.savez(out,**data)
def report():
    data=np.load(D/'challenge.npz')
    tall={}
    for spec in inventory():
        if spec[0]!='Amateur':continue
        ground=np.array(list(truth(spec).values()))[:,1:]
        pred=data['-'.join(spec[:3])]
        a=np.array([[counts(ground,k,rad) for k in pred.transpose(1,0,2)] for rad in [4,2]])
        tall.setdefault(spec[1],np.zeros_like(a))
        tall[spec[1]]+=a
    M=np.array([v for k,v in sorted(tall.items())]);tot=M.sum(0)
    assert len(M)==3 and np.all(tot.sum(-1)==9466)
    print('thresholds',cuts)
    print('F1 rows 4 and 2',np.round(metrics(tot)[...,2]*100,4))
    cvsum=np.zeros((2,5),int)
    for i in range(len(M)):
        values=metrics(tot[0]-M[i,0])[:,2]
        b=min(range(9),key=lambda j:(-values[j],abs(j-4),j))
        cvsum+=M[i,:,b];print('left out',i+1,cuts[b],metrics(M[i,0,b])[2]*100)
    print('out-of-match picks pooled',np.round(metrics(cvsum)[:,2]*100,4))
if __name__=='__main__':run();report()
