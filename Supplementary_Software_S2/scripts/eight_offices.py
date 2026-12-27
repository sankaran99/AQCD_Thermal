from common import *
import sys
E8=['Bull_office_Debbie','Bull_office_Myron','Eagle_office_Marisela','Eagle_office_Randolph','Fox_office_Alice','Fox_office_Bernard','Hog_office_Nia','Hog_office_Sydney']
R=[]
for b in E8:
    o=pd.read_parquet(f'../res/{b}.parquet'); t=o[o.block==3]; tr=o[o.block==0]; y=t.target; g=y.max()-y.min()
    o['Persistence']=o.lag1;o['Seasonal']=o.lag24; t=o[o.block==3]
    hi=y>=np.quantile(tr.target,.9); rp=(t.lag1-t.lag2).abs()>=np.quantile((tr.lag1-tr.lag2).abs(),.9)
    for m in ['Persistence','Seasonal','Ridge','XGB','LightGBM','Fourier','D1','D2','D3','Shuf42','Shuf43','Shuf44','AQTR','dGBM','dAQTR','dFourier','dShuf42','dGBMtuned','dRidge']:
        e=y-t[m]; R.append(dict(b=b,m=m,MAE=e.abs().mean(),nMAE=100*e.abs().mean()/g,nR=100*np.sqrt((e**2).mean())/g,R2=1-(e**2).sum()/((y-y.mean())**2).sum(),CV=100*np.sqrt((e**2).mean())/y.mean(),hi=100*np.maximum(e[hi],0).mean()/g if hi.any() else np.nan,rp=100*np.maximum(e[rp],0).mean()/g))
R=pd.DataFrame(R); print(R.groupby('m')[['nMAE','nR','R2','hi','rp']].mean().round(3)); print(R[R.m=='AQTR'].round(3)); print(R.pivot(index='b',columns='m',values='nMAE')[['LightGBM','D2','AQTR']].round(3))
d=pd.concat([pd.read_parquet(f'../res/{b}.parquet').query('block==3').depth.rename(b) for b in E8],axis=1); print(d.stack().value_counts(), d.mean())
