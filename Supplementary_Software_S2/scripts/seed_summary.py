import sys; sys.path.insert(0,'.')
from replay import *
import glob
A=pd.read_csv('../res/office_errors.csv'); ad=[b for b in A[(A.g>0)&~A.b.isin(E8)].b]
R=[]
for b in ad+E8:
    o=pd.read_parquet(f'../res/seed_{b}.pq').query('block==3'); g=o.target.max()-o.target.min()
    for c in o.columns:
        if c[-2]=='_': m,s=c.rsplit('_',1); R.append((b,b in E8,m,int(s),100*(o.target-o[c]).abs().mean()/g))
    q=pd.read_parquet(f'../res/{b}.parquet').query('block==3')
    for m in ['dGBM','dAQTR','dFourier']+(['LightGBM','AQTR'] if b in E8 else []): R.append((b,b in E8,m,42,100*(q.target-q[m]).abs().mean()/g))
R=pd.DataFrame(R,columns=['b','e','m','s','v']); R.to_csv('../res/seed_errors.csv',index=False)
t=R.groupby(['e','m','s']).v.mean().unstack('s').round(4); print(t.to_string())
P=R[~R.e].pivot_table(index=['s','b'],columns='m',values='v'); d=(P.dAQTR-P.dGBM); print('Q-GBM',d.groupby('s').mean().round(4).to_dict(),'wins',(d<0).groupby('s').sum().to_dict()); d=(P.dAQTR-P.dFourier); print('Q-F',d.groupby('s').mean().round(4).to_dict())
m=(P.dAQTR-P.dGBM).groupby('b').mean(); print('seed-avg',m.mean(),m.median(),(m<0).sum()); si=m.groupby(lambda x:x.split('_')[0]).mean(); from scipy import stats; h=stats.t.ppf(.975,6)*si.std()/7**.5; print('site',si.mean(),si.mean()-h,si.mean()+h, stats.wilcoxon(m).pvalue)
# replay
import replay
def rs(b,m,kind,s):
    f=f'../res/{b}.parquet' if s==42 else f'../res/seed_{b}.pq'; o=pd.read_parquet(f); c=m if s==42 else f'{m}_{s}'
    sc=1000/o.target[o.block==0].max(); ca=o[o.block==2]; mg=margin((ca.target-ca[c]).to_numpy(),kind); t=o[o.block==3]
    req=sc*np.maximum(0,t[c]+mg).to_numpy(); Q=sc*t.target.to_numpy(); T=t.wetbulb.to_numpy(); Ac=[commit(a,x) for a,x in zip(req,T)]; r=np.array([operate(a,q,x) for a,q,x in zip(Ac,Q,T)]); ts=t.timestamp.to_numpy()
    return r[:,0].sum()/1e3,r[:,1].sum()/1e3,sum(Ac[i]!=Ac[i-1] and ts[i]-ts[i-1]==np.timedelta64(1,'h') for i in range(1,len(Ac)))
W=[]
for m in ['LightGBM','AQTR','dGBM','dAQTR','dFourier']:
    for k in ['signed','absolute']:
        for s in [42,1,2,3,4,5]: W.append((m,k,s)+tuple(np.sum([rs(b,m,k,s) for b in E8],axis=0)))
W=pd.DataFrame(W,columns=['m','k','s','E','U','ch']); W.to_csv('../res/seed_replay_totals.csv',index=False); print(W.to_string())
Z=W.set_index(['m','k','s'])
for m in ['AQTR','dGBM','dAQTR','dFourier']:
    for k in ['signed','absolute']: x=(Z.loc[(m,k)]-Z.loc[('LightGBM',k)]); print(m,k,x.mean().round(3).to_dict(),x.min().round(3).to_dict(),x.max().round(3).to_dict())
