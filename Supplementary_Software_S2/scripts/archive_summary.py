import sys; sys.path.insert(0,'.')
from common import *
import glob
from scipy import stats
E8=['Bull_office_Debbie','Bull_office_Myron','Eagle_office_Marisela','Eagle_office_Randolph','Fox_office_Alice','Fox_office_Bernard','Hog_office_Nia','Hog_office_Sydney']
R=[];n=0;nt=0
for f in sorted(glob.glob('../res/*_office_*.parquet')):
    b=f.split('/')[-1][:-8]; o=pd.read_parquet(f); o['Persistence']=o.lag1; o['mixL']=(o.dGBM+o.LightGBM)/2; o['mixA']=(o.dGBM+o.AQTR)/2
    t=o[o.block==3]; tr=o[o.block==0]; y=t.target; g=y.max()-y.min(); n+=len(o); nt+=len(t)
    r=dict(b=b,site=b.split('_')[0],nt=len(t),g=g,out=(100*((y>tr.target.max())|(y<tr.target.min())).mean()),shift=abs(y.mean()-tr.target.mean())/g if g else np.nan, trn=len(tr),a=t.timestamp.min(),z=t.timestamp.max(),ratio=y.max()/max(tr.target.max(),1e-9),bias=(t.LightGBM-y).mean()/g*100 if g else np.nan,biasd=(t.dGBM-y).mean()/g*100 if g else np.nan)
    for m in ['Persistence','LightGBM','AQTR','Fourier','dGBM','dAQTR','dFourier','dShuf42','dShuf43','dShuf44','dGBMtuned','Ridge','dRidge','mixL','mixA']:
        r['MAE_'+m]=(y-t[m]).abs().mean(); r[m]=100*r['MAE_'+m]/g if g else np.nan
    R.append(r)
R=pd.DataFrame(R); R['dShuf']=R[['dShuf42','dShuf43','dShuf44']].mean(axis=1); R['MAE_dShuf']=R[['MAE_dShuf42','MAE_dShuf43','MAE_dShuf44']].mean(axis=1)
R.to_csv('../res/office_errors.csv',index=False)
if __name__=='__main__':
    print(len(R),n,nt, R[R.g==0][['b','nt']].values.tolist(), R[R.g>0].nt.sum())
    A=R[(R.g>0)&~R.b.isin(E8)]; O=R[R.b.isin(E8)]; print(len(A),A.nt.sum(),A.site.value_counts().to_dict())
    for m in ['Persistence','Ridge','dRidge','LightGBM','AQTR','Fourier','dGBM','dGBMtuned','dAQTR','dFourier','dShuf','mixL','mixA']: print(f"{m:12s}{O[m].mean():.3f} {A[m].mean():.3f} med124={A[m].median():.3f} medMAE={R['MAE_'+m].median():.2f}")
    def c(a,b):
        d=A[a]-A[b]; s=d.groupby(A.site).mean(); w=stats.wilcoxon(d); h=stats.t.ppf(.975,len(s)-1)*s.std()/np.sqrt(len(s))
        lo=[ (d[A.site!=x]).mean() for x in s.index]; drop=d.drop(d.abs().idxmax()).mean()
        rng=np.random.default_rng(0); S=list(s.index); G=[d[A.site==x].values for x in S]; bs=[]
        for _ in range(10000):
            k=rng.integers(0,len(S),len(S)); q=[rng.choice(G[i],len(G[i])) for i in k]; bs.append(np.concatenate(q).mean())
        print(f"{a}-{b}: mean {d.mean():.4f} med {d.median():.4f} wins {(d<0).sum()} site {s.mean():.4f} [{s.mean()-h:.4f},{s.mean()+h:.4f}] LOSO {min(lo):.3f}..{max(lo):.3f} dropmax {drop:.4f} W p={w.pvalue:.3g} boot {np.percentile(bs,[2.5,97.5]).round(4)}"); return s
    for a,b in [('dAQTR','LightGBM'),('dGBM','LightGBM'),('dAQTR','dGBM'),('dAQTR','dFourier'),('dAQTR','dShuf'),('dFourier','dGBM'),('dGBMtuned','dGBM'),('dAQTR','dGBMtuned'),('dAQTR','Persistence'),('AQTR','LightGBM'),('dGBM','Persistence'),('LightGBM','Persistence')]: s=c(a,b); print(s.round(4).to_dict())
    d=A.LightGBM-A.dGBM; print('gain vs out-of-range share',stats.spearmanr(d,A.out),'shift',stats.spearmanr(d,A['shift']))
    h=A.out>0; print(h.sum(),d[h].mean(),d[~h].mean(),d[h].median(),d[~h].median()); h=A.out>5; print('>5%',h.sum(),d[h].mean(),d[~h].mean(), d[h].median(), d[~h].median())
    A=A.assign(d=d); print(A.sort_values('d')[['b','trn','nt','out','shift','ratio','bias','biasd','LightGBM','dGBM','dAQTR','Persistence','d']].tail(10).to_string()); print(A.sort_values('d')[['b','out','shift','LightGBM','dGBM','d']].head(5).to_string())
