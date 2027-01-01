"""134巡目の決まり(決まった時刻の、直前30分と同じ向きの注文だけ5分待つ)を、past137.py の期間で測る。引数: check / 05"""
import sys,numpy as np,pandas as pd,rb_path,cells
m=sys.argv[1];Z=np.load(rb_path.M+f'past_{m}.npz');ms,O,N,j,dO,fin,di,ud=[Z[k] for k in('ms','O','N','j','dO','fin','di','ud')];w=Z['W'][j];N=np.nan_to_num(N[j]);nd=len(ud);dt=pd.to_datetime(ud,unit='D');wk=(ud+3)%7<5;sr=lambda y:y.mean()/y.std()*252**.5
a=np.zeros(nd);k=np.zeros(nd);cells.parts(w,dO,fin,N,np.zeros(len(j),bool),np.zeros(len(j),np.int64),np.zeros(1),di,.0086,a,k);y=a-k
i=np.minimum(j+1,len(ms)-1);d5=np.where(ms[i]-ms[j]==300000,O[i].astype(float)-O[j],0.);dw=np.diff(np.r_[0.,w]);r=np.r_[0.,np.diff(O[j].astype(float))]*np.r_[False,np.diff(ms[j])==1800000]
u=pd.DatetimeIndex(pd.to_datetime(ms[j],unit='ms',utc=True)).tz_convert('America/New_York');mi=(u.hour*60+u.minute).values;P=[wk&(dt>=a)&(dt<b) for a,b in((('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'),('2015-04-01','2021-07-01')) if m=='check' else (('2006-02-01','2010-01-01'),('2010-01-01','2015-01-01'),('2006-02-01','2015-01-01')))];T=[]
for q in np.unique(mi):
    s=(mi==q)&(dw*r>0);h=np.bincount(di,np.where(s,-dw*d5,0.),minlength=nd);T.append((f'{q//60:02d}:{q%60:02d}',int(s.sum()),*[round(float(sr((y+h)[p])-sr(y[p])),4) for p in P]))
T=pd.DataFrame(T,columns=['時刻','注文','前半','後半','全部']).sort_values('全部',ascending=False).reset_index(drop=True);print('候補2',[round(float(sr(y[p])),3) for p in P],'節目',len(T));print(T.head(5).to_string());print(T[T['時刻']=='16:00'].to_string())
