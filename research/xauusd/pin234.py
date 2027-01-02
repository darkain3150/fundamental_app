"""234巡目: オプションの期日の節目への引き寄せ。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,rest203 as q
h=q.base();h=h[(h.ms>=pd.Timestamp('2021-10-01').value//10**6)&(h.ms<pd.Timestamp('2026-01-01').value//10**6)];t=pd.to_datetime(h.ms.values,unit='ms',utc=True).tz_convert('America/New_York');m=t.hour*60+t.minute;day=t.normalize();o,hi,lo,N,st=(h[c].values for c in('o','h','l','N','st'));R=[]
S=np.flatnonzero((m==600)&(t.dayofweek<5))
for i in S:
    if st[i] or not N[i]>0: continue
    e=i
    while e+1<len(o) and day[e]==day[i] and m[e]<810: e+=1
    if day[e]!=day[i] or m[e]!=810: continue                                   # 13:30 の足がない短縮日は除く
    for nm,off in(('節目',0.),('25$ずれ',25.)):
        L=np.round((o[i]-off)/50)*50+off;d=(L-o[i])/N[i]
        if not .1<=abs(d)<=.5: continue
        p=np.sign(d);x=e;w='時刻'
        for u in range(i,e):
            if (lo[u]<=o[i]-.5*N[i]) if p>0 else (hi[u]>=o[i]+.5*N[i]): x=u+1;w='損切り';break
            if (hi[u]>=L) if p>0 else (lo[u]<=L): x=u+1;w='届いた';break
        R.append((day[i].tz_localize(None),nm,t[i].dayofweek,p,w,p*(o[x]-o[i])/N[i]*100))
d=pd.DataFrame(R,columns='日 値 曜 向 終 前'.split());d['後']=d.前-1.72;d['期']=np.where(d.日<'2024-01-01','A','B');g=lambda v:f'{len(v)}回 後 {v.mean():.2f} ÷誤差 {v.mean()/v.std()*len(v)**.5:.2f}'
for nm in('節目','25$ずれ'):
    for w,i in(('金曜',d.曜==4),('月〜木',d.曜<4)):
        v=d[(d.値==nm)&i];print(nm,w,{s:g(v.後[v.期==s]) for s in'AB'},'合計',g(v.後),'費用前',round(v.前.mean(),2),'ばらつき',round(v.前.std(),1),'届いた・損切り',[round((v.終==k).mean(),2) for k in('届いた','損切り')])
v=d[(d.値=='節目')&(d.曜==4)];print('金曜の節目 年ごと',v.groupby(v.日.dt.year).後.mean().round(1).to_dict(),'買い・売り',[g(v.後[v.向==k]) for k in(1,-1)]);z=[d[(d.値==a)&b].前 for a,b in(('節目',d.曜==4),('節目',d.曜<4),('25$ずれ',d.曜==4))];print('差の÷誤差 対 月〜木・対 ずれ',[round(float((z[0].mean()-y.mean())/(z[0].var()/len(z[0])+y.var()/len(y))**.5),2) for y in z[1:]])
