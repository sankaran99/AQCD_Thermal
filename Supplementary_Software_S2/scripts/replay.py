from common import *
from plant import *
import functools, sys
E8=['Bull_office_Debbie','Bull_office_Myron','Eagle_office_Marisela','Eagle_office_Randolph','Fox_office_Alice','Fox_office_Bernard','Hog_office_Nia','Hog_office_Sydney']
p=Pl(); SUB=[a for k in (1,2,3) for a in itertools.combinations(range(3),k)]
MINREQ=110.
def commit(q,T):
    if q<=0: return None
    return p.vert(min(max(q,MINREQ),1700.),T)[0]
def operate(A,Q,T):
    if Q<=0: return 0.,0.
    if A is None: return 0.,Q
    cap=p.C[list(A)].sum(); mn=(p.M[list(A)]*p.C[list(A)]).sum(); un=max(0,Q-cap); s=min(Q,cap)
    if s<mn: return p.vert(mn,T,[A])[1]*s/mn, un
    return p.vert(s,T,[A])[1],un
def margin(e,kind):
    if kind=='none': return 0.
    e=np.abs(e) if kind=='absolute' else e
    n=len(e); k=min(n,int(np.ceil(.9*(n+1)))); return np.sort(e)[k-1]
def run(b,m,kind):
    o=pd.read_parquet(f'../res/{b}.parquet'); o['Persistence']=o.lag1; o['Oracle']=o.target
    s=1000/o.target[o.block==0].max(); c=o[o.block==2]; mg=margin((c.target-c[m]).to_numpy(),kind); t=o[o.block==3]
    req=s*np.maximum(0,t[m]+mg).to_numpy(); Q=s*t.target.to_numpy(); T=t.wetbulb.to_numpy()
    A=[commit(a,x) for a,x in zip(req,T)]; r=np.array([operate(a,q,x) for a,q,x in zip(A,Q,T)])
    ts=t.timestamp.to_numpy(); ch=[None]+[(A[i]!=A[i-1]) if (ts[i]-ts[i-1])==np.timedelta64(1,'h') else None for i in range(1,len(A))]
    return dict(b=b,m=m,k=kind,A=A,E=r[:,0],U=r[:,1],ch=sum(x is True for x in ch),cov=(Q<=req+1e-9),req=req,Q=Q,mg=mg,s=s,ts=ts)
if __name__=='__main__':
    import pickle; out={}
    for m in ['LightGBM','AQTR','Persistence','dGBM','dAQTR','dFourier','Oracle']:
        for k in (['none'] if m=='Oracle' else ['signed','absolute','none']):
            R=[run(b,m,k) for b in E8]; out[m,k]=R
            print(f"{m:12s}{k:9s} E={sum(r['E'].sum() for r in R)/1000:.3f} U={sum(r['U'].sum() for r in R)/1000:.3f} peak={max(r['E'].max() for r in R):.2f} ch={sum(r['ch'] for r in R)} cov={100*np.mean(np.concatenate([r['cov'] for r in R])):.2f} short_h={sum((r['U']>1e-7).sum() for r in R)} maxreq={max(r['req'].max() for r in R):.1f} Q={sum(r['Q'].sum() for r in R)/1000:.3f}",flush=True)
    pickle.dump(out,open('../res/replay.pkl','wb'))
