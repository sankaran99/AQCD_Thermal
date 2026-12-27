import numpy as np, pandas as pd, json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
D='../data/'
WX=['airTemperature','dewTemperature','cloudCoverage','seaLvlPressure','windSpeed']
LAGS=[1,2,3,6,12,24,48,168]; ROLLS=[6,24,168]; SEED=42
def dataset(b,cw,weather):
    site=b.split('_')[0]
    z=cw[['timestamp',b]].rename(columns={b:'y'}).copy()
    w=weather.loc[weather.site_id.eq(site),['timestamp']+WX].sort_values('timestamp').copy()
    w[WX]=w[WX].ffill(); z=z.merge(w,on='timestamp',how='left').sort_values('timestamp'); z[WX]=z[WX].ffill()
    for l in LAGS: z[f'lag{l}']=z.y.shift(l)
    s=z.y.shift(1)
    for v in ROLLS: z[f'rmean{v}']=s.rolling(v).mean(); z[f'rstd{v}']=s.rolling(v).std()
    z['ramp1']=z.lag1-z.lag2; z['ramp24']=z.lag1-z.lag24
    for c in WX: z[c+'_lag1']=z[c].shift(1)
    T,Td=z.airTemperature_lag1,z.dewTemperature_lag1
    z['rh_lag1']=(100*np.exp((17.625*Td)/(243.04+Td)-(17.625*T)/(243.04+T))).clip(0,100)
    z['cooling_degree']=(T-18.).clip(lower=0); RH=z.rh_lag1
    z['wetbulb']=(T*np.arctan(0.151977*np.sqrt(RH+8.313659))+np.arctan(T+RH)-np.arctan(RH-1.676331)+0.00391838*RH**1.5*np.arctan(0.023101*RH)-4.686035)
    for n,v,p in [('hour',z.timestamp.dt.hour,24),('dow',z.timestamp.dt.dayofweek,7),('doy',z.timestamp.dt.dayofyear,365.25)]:
        z[n+'_sin']=np.sin(2*np.pi*v/p); z[n+'_cos']=np.cos(2*np.pi*v/p)
    F=[f'lag{k}' for k in LAGS]+[f'rmean{k}' for k in ROLLS]+[f'rstd{k}' for k in ROLLS]+['ramp1','ramp24']+[c+'_lag1' for c in WX]+['rh_lag1','cooling_degree','wetbulb','hour_sin','hour_cos','dow_sin','dow_cos','doy_sin','doy_cos']
    z['target']=z.y
    return z[['timestamp','target']+F].dropna().reset_index(drop=True),F
NQ=4;DIM=16;PAIRS=[];ZS=[];PERM=[]
for q in range(4):
    m=1<<(3-q); i0=np.array([i for i in range(16) if not i&m]); PAIRS.append((i0,i0|m)); ZS.append(np.array([-1. if i&m else 1. for i in range(16)]))
for c in range(4):
    t=(c+1)%4; cm=1<<(3-c); tm=1<<(3-t); PERM.append(np.array([i^tm if i&cm else i for i in range(16)]))
def ry(s,a,q):
    i0,i1=PAIRS[q]; a0=s[:,i0].copy();a1=s[:,i1].copy();c=np.cos(a/2)[:,None];d=np.sin(a/2)[:,None]; s[:,i0]=c*a0-d*a1; s[:,i1]=d*a0+c*a1
def rz(s,a,q):
    i0,i1=PAIRS[q]; s[:,i0]*=np.exp(-.5j*a)[:,None]; s[:,i1]*=np.exp(.5j*a)[:,None]
def ro(s):
    p=np.abs(s)**2; v=[p@ZS[q] for q in range(4)]+[p@(ZS[q]*ZS[(q+1)%4]) for q in range(4)]
    v+=[2*np.real(np.sum(np.conj(s[:,PAIRS[q][0]])*s[:,PAIRS[q][1]],axis=1)) for q in range(4)]
    return np.column_stack(v)
def layer(s,A,l):
    for q in range(4):
        ry(s,(.85+.25*l)*A[:,q]+.15*A[:,(q-1)%4],q); rz(s,(.55+.2*l)*A[:,q]-.12*A[:,(q+1)%4]+.08*(l+1),q)
    for q in (range(4) if l%2==0 else reversed(range(4))):
        n=np.empty_like(s); n[:,PERM[q]]=s; s=n
    for q in range(4): ry(s,.22*np.sin(A[:,q]*A[:,(q+1)%4])*(l+1),q)
    return s
def levels(A):
    s=np.zeros((len(A),16),complex); s[:,0]=1; o=[]
    for l in range(3): s=layer(s,A,l); o.append(ro(s))
    return o
def sel(L,d): 
    o=np.empty_like(L[0])
    for k in (1,2,3): o[d==k]=L[k-1][d==k]
    return o
DC=['rstd24','ramp1','cooling_degree','rh_lag1']; DW=np.array([.45,.3,.15,.1])
def router(tr):
    m=tr[DC].median(); q=(tr[DC].quantile(.75)-tr[DC].quantile(.25)); q=q.where(q>1e-9,1e-9)
    sc=lambda p:(np.abs((p[DC]-m)/q)*DW).sum(axis=1).to_numpy()
    a,b=np.quantile(sc(tr),[.5,.8]); 
    return sc,(lambda D: np.where(D<=a,1,np.where(D<=b,2,3)))
