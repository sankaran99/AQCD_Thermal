import sys; sys.path.insert(0,'.')
from run_forecasts import *
SEEDS=[1,2,3,4,5]
def lgs(l,t,s): return LGBMRegressor(n_estimators=t,num_leaves=l,learning_rate=.025,min_child_samples=30,subsample=.9,colsample_bytree=.9,reg_lambda=1.5,reg_alpha=.05,random_state=s,verbosity=-1,n_jobs=1)
def two(b):
    f=f'../res/{b}.parquet'; g=f'../res/seed_{b}.pq'
    if os.path.exists(g) or not os.path.exists(f): return
    o=pd.read_parquet(f); df,F=dataset(b,cw,weather); ntr=(o.block==0).sum(); X=StandardScaler().fit(df.iloc[:ntr][F]).transform(df[F]); A=np.pi*np.tanh(PCA(4,random_state=42).fit(X[:ntr]).transform(X)); L=levels(A); Q=sel(L,o.depth.to_numpy())
    W=np.random.default_rng(42).normal(size=(4,6)); FZ=np.c_[np.cos(A@W),np.sin(A@W)]
    y=df.target.to_numpy(); l1=df.lag1.to_numpy(); l,t=int(o.leaves[0]),int(o.trees[0]); r=o[['timestamp','target','lag1','wetbulb','block']].copy()
    for s in SEEDS:
        P={'dGBM':(X,1),'dAQTR':(np.c_[X,Q],1),'dFourier':(np.c_[X,FZ],1)}
        if b in E8: P.update(LightGBM=(X,0),AQTR=(np.c_[X,Q],0))
        for k,(Z,d) in P.items(): r[f'{k}_{s}']=l1*d+lgs(l,t,s).fit(Z[:ntr],(y-l1*d)[:ntr]).predict(Z)
    r.to_parquet(g); print(b,flush=True)
if __name__=='__main__':
    with Pool(2) as p: list(p.imap_unordered(two,E8+[b for b in ALL if b not in E8],chunksize=1))
    print('DONE')
