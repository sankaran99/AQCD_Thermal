import sys,os,time,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'.')
from common import *
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from multiprocessing import Pool
E8=['Bull_office_Debbie','Bull_office_Myron','Eagle_office_Marisela','Eagle_office_Randolph','Fox_office_Alice','Fox_office_Bernard','Hog_office_Nia','Hog_office_Sydney']
cw=pd.read_csv(D+'cw.csv',parse_dates=['timestamp']); weather=pd.read_csv(D+'w.csv',parse_dates=['timestamp'])
meta=pd.read_csv(D+'meta.csv'); ALL=meta[(meta.primaryspaceusage=='Office')&(meta.chilledwater=='Yes')].building_id.tolist()
def lg(l,t): return LGBMRegressor(n_estimators=t,num_leaves=l,learning_rate=.025,min_child_samples=30,subsample=.9,colsample_bytree=.9,reg_lambda=1.5,reg_alpha=.05,random_state=42,verbosity=-1,n_jobs=1)
def one(b):
    out=f'../res/{b}.parquet'
    if os.path.exists(out): return
    df,F=dataset(b,cw,weather); n=len(df)
    if n==0: print('EMPTY',b,flush=True); return
    ntr=int(.7*n); nv=int(.15*n); nt=nv//2
    tr=df.iloc[:ntr]; sc=StandardScaler().fit(tr[F]); X=sc.transform(df[F]); pca=PCA(4,random_state=42).fit(X[:ntr]); A=np.pi*np.tanh(pca.transform(X))
    y=df.target.to_numpy(); l1=df.lag1.to_numpy(); L=levels(A); S,R=router(tr); score=S(df); d=R(score)
    Q=sel(L,d); W=np.random.default_rng(42).normal(size=(4,6)); FZ=np.c_[np.cos(A@W),np.sin(A@W)]
    tu=slice(ntr,ntr+nt); P={}
    best=None
    for l in (12,24):
        for t in (250,450):
            m=lg(l,t).fit(X[:ntr],y[:ntr]); e=np.abs(y[tu]-m.predict(X[tu])).mean()
            if best is None or e<best[0]: best=(e,l,t,m)
            if b=='Fox_office_Alice': P[f'lgb_{l}_{t}']=m.predict(X)
    _,l,t,m=best; P['LightGBM']=m.predict(X)
    def fit(Z,tgt=y): return lg(l,t).fit(Z[:ntr],tgt[:ntr]).predict(Z)
    dy=y-l1
    P['AQTR']=fit(np.c_[X,Q]); P['Fourier']=fit(np.c_[X,FZ])
    P['dGBM']=l1+fit(X,dy); P['dAQTR']=l1+fit(np.c_[X,Q],dy); P['dFourier']=l1+fit(np.c_[X,FZ],dy)
    edges=[0,ntr,ntr+nv,n]
    for s in (42,43,44):
        rs=np.random.default_rng(s); ds=d.copy()
        for i in range(3): ds[edges[i]:edges[i+1]]=rs.permutation(d[edges[i]:edges[i+1]])
        P[f'dShuf{s}']=l1+fit(np.c_[X,sel(L,ds)],dy)
        if b in E8: P[f'Shuf{s}']=fit(np.c_[X,sel(L,ds)])
    # change target with its own tuning
    bb=None
    for a in (12,24):
        for c in (250,450):
            m=lg(a,c).fit(X[:ntr],dy[:ntr]); p=l1+m.predict(X); e=np.abs(y[tu]-p[tu]).mean()
            if bb is None or e<bb[0]: bb=(e,p)
    P['dGBMtuned']=bb[1]
    P['Ridge']=Ridge(alpha=10).fit(X[:ntr],y[:ntr]).predict(X); P['dRidge']=l1+Ridge(alpha=10).fit(X[:ntr],dy[:ntr]).predict(X)
    if b in E8:
        for k in (1,2,3): P[f'D{k}']=fit(np.c_[X,L[k-1]])
        bx=None
        for dep in (3,6):
            for nn in (200,350):
                m=XGBRegressor(n_estimators=nn,max_depth=dep,learning_rate=.035,subsample=.9,colsample_bytree=.9,reg_lambda=2.,random_state=42,n_jobs=1,verbosity=0).fit(X[:ntr],y[:ntr]); p=m.predict(X); e=np.abs(y[tu]-p[tu]).mean()
                if bx is None or e<bx[0]: bx=(e,p)
        P['XGB']=bx[1]
    o=df[['timestamp','target','lag1','lag2','lag24','wetbulb']].copy()
    for k,v in P.items(): o[k]=v
    o['score']=score; o['depth']=d; o['block']=np.r_[np.zeros(ntr),np.ones(nt),np.full(nv-nt,2),np.full(n-ntr-nv,3)].astype(int); o['leaves']=l; o['trees']=t
    o.to_parquet(out); print(b,n,l,t,flush=True)
if __name__=='__main__':
    order=E8+[b for b in ALL if b not in E8]
    with Pool(2) as p: list(p.imap_unordered(one,order,chunksize=1))
    print('DONE')
