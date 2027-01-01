"""134巡目: 候補2の注文を、決まった時刻だけ5分待つ。決めごとは TICK_RESULTS.md"""
import os,sys,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE));import base,cells,judge
from score import Box
B=Box(rb_path.M+'lex3_tmp.npz');_,D,*_=base.get();w=judge.cand2(B);sr=lambda y:y.mean()/y.std()*252**.5
d5=np.zeros(len(B.x));mis=0
for q in range(3):
    d=D['now' if q==2 else 'old'];r=np.flatnonzero(B.b==q);i=np.searchsorted(d['ms'],B.ms[r]);assert (d['ms'][i]==B.ms[r]).all();g=np.median(B.O[r]/d['O'][i]);mis+=int((np.abs(d['O'][i]*g-B.O[r])>1e-6*B.O[r]).sum());k=np.minimum(i+1,len(d['ms'])-1);ok=d['ms'][k]-d['ms'][i]==300000;d5[r]=np.where(ok,(d['O'][k]-d['O'][i])*g,0.)
g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);P=[B.wk&(B.db==i) for i in range(3)]+[B.wk];y=g-k;b0=np.array([sr(y[p]) for p in P]);print('始値の食い違い',mis,'候補2',b0.round(2))
dw=np.diff(np.r_[0.,w])*np.r_[True,B.b[1:]==B.b[:-1]];r=np.r_[0.,np.diff(B.x.astype(float))]*np.r_[False,np.diff(B.ms)==1800000];u=pd.DatetimeIndex(pd.to_datetime(B.ms,unit='ms',utc=True)).tz_convert('America/New_York');mi=(u.hour*60+u.minute).values;R=[]
for m in np.unique(mi):
    a=(mi==m)&(dw*r>0);h=np.bincount(B.di,np.where(a,-dw*d5,0.),minlength=B.nd)          # 5分後の値で約定した分の差。買い増しなら、下がった分だけ得
    R.append((f'{m//60:02d}:{m%60:02d}',int(a.sum()),round(float((np.abs(dw)*B.N)[a].sum()/max((np.abs(dw)*B.N).sum(),1e-9)*100),1),*[round(float(sr((y+h)[p])-b),3) for p,b in zip(P,b0)]))
T=pd.DataFrame(R,columns=['時刻','注文','注文量の%','s1','s2','s3','全部']).sort_values('全部',ascending=False);print('節目',len(T));print(T.head(6).to_string(index=False));print(T.tail(3).to_string(index=False));print(T[T['時刻']=='16:00'].to_string(index=False))
h=np.bincount(B.di,np.where(dw*r>0,-dw*d5,0.),minlength=B.nd);h2=np.bincount(B.di,-dw*d5,minlength=B.nd);print('全部の時刻で同じ決まり',[round(float(sr((y+h)[p])-b),3) for p,b in zip(P,b0)],'全部の注文を5分待つ',[round(float(sr((y+h2)[p])-b),3) for p,b in zip(P,b0)])
