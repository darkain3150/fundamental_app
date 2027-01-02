"""232巡目: 案2の終わりをサーバー側の注文で出した時の、取引ごとの差。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,chk203 as c,rest203 as q
H={2021:.1885,2022:.1885,2023:.1885,2024:.2235,2025:.3885,2026:.445};S=.05;h=q.base();Z=[]
x1=pd.read_pickle(c.BF);a=h[(h.ms>=pd.Timestamp('2021-07-01').value//10**6)&(h.ms<pd.Timestamp('2023-01-10').value//10**6)]
for x,st,lo,hi in((a[list('ohlc')],dict(zip(a.index.tolist(),a.st.tolist())),'2021-10-01','2023-01-01'),(x1,None,'2023-01-31','2026-12-01')):
    k,P,T,_=c.run((),x,st);o,hg,l=(x[v].values for v in'ohl');N=h.N.reindex(k).values;t=pd.to_datetime(k*300000,unit='ms')
    for p,e,i,r,sl,tp in T[['D','E','X','w','sl','tp']].itertuples(index=False):
        if r==2 or i+1>=len(k) or not(pd.Timestamp(lo)<=t[e]<pd.Timestamp(hi)) or not N[e]>0: continue
        b=H[t[i].year];now=p*o[i+1]-b-S;v=[]
        for useS,useT in((0,1),(1,0),(1,1)):            # 建てた足から順に、気配で判定する(中値が届かなくても逆指値は発動する)
            new=now;f=0
            for u in range(e,i+1):
                bad=(l[u]-b if p>0 else -(hg[u]+b));good=(hg[u]-b if p>0 else -(l[u]+b));op=p*o[u]-b
                if useS and bad<=p*sl: new=min(p*sl,op if u>e else 9e9)-S;f=1;break
                if useT and good>=p*tp: new=max(p*tp,op);f=3;break
            v+=[(new-now)/N[e]*100,f,u<i]
        Z.append((t[e],t[i].year,p,r,*v))
d=pd.DataFrame(Z,columns='t y p r 利確だけ f1 e1 損切りだけ f2 e2 両方 f3 e3'.split());d['期']=np.where(d.t<'2024-01-01','21-10〜23',np.where(d.t<'2026-01-01','24〜25','26'));g=lambda v:f'{len(v)}回 平均{v.mean():.3f} 合計{v.sum():.0f} ÷誤差{v.mean()/v.std()*len(v)**.5:.2f}'
print('単位=値幅の% 取引',len(d),'利確',int((d.r==3).sum()),'うち指値が約定',int((d.f1[d.r==3]==3).sum()),'損切り',int((d.r==1).sum()),'利確するはずが逆指値で切られた',int(((d.r==3)&(d.f2==1)).sum()),'元より早い足で切られた',int(((d.f2==1)&d.e2).sum()))
for nm in('利確だけ','損切りだけ','両方'):
    print(nm,{s:g(d[nm][d.期==s]) for s in('21-10〜23','24〜25','26')},'選ぶ期間',g(d[nm][d.期!='26']),'年ごと',d.groupby('y')[nm].sum().round(0).to_dict())
