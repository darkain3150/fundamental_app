"""130巡目の点検: 直前30分の動きと逆に30分持つ形を、ニューヨークの30分ごとに並べる。遅れ0・5・10分。単位は20日の値幅に対する%(1回あたり、費用前)"""
import numpy as np,pandas as pd,path129 as P
from score import Box
import rb_path
B=Box(rb_path.M+'lex3_tmp.npz');F=P.five();u=pd.DatetimeIndex(pd.to_datetime(B.ms,unit='ms',utc=True)).tz_convert('America/New_York');mi=(u.hour*60+u.minute).values;R=[]
for q in range(3):
    ms,c=F['now' if q==2 else 'old'];r=np.flatnonzero((B.b==q)&(B.N>0));t=B.ms[r];n=B.N[r]
    def px(d): i=np.searchsorted(ms,t+d*60000)-1;i=np.maximum(i,0);ok=(t+d*60000-ms[i])<=600000;return np.where(ok,c[i],np.nan)   # その時刻までに終わった最後の足の終値
    a,b0,e=px(-30),px(0),px(30);s=-np.clip((b0-a)/(n*46**-.5),-1,1)
    for L in(0,5,10): R.append(pd.DataFrame(dict(q=q,L=L,m=mi[r],y=s*(px(30+L)-px(L))/n*100,w=np.abs(s),y2=s*(e-px(L))/n*100)).dropna())
R=pd.concat(R);R['d']=R.m.map(lambda m:f'{m//60:02d}:{m%60:02d}')
T=R.groupby(['d','L','q'])[['y','w']].sum();g=(T.y/T.w).unstack(['L','q']).round(2);z=R.groupby(['d','L','q']).y.agg(lambda v:v.mean()/v.std()*len(v)**.5).unstack(['L','q']).round(1)
print('持った量1あたりの利益(値幅%)。往復の費用は 1.72');print(g.to_string());print('大きさ(平均÷誤差)');print(z[[0,5]].to_string())
