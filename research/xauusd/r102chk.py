"""102巡目: 100巡目の部分を別のコード(普通の繰り返し、日ごとの辞書)で組み直し、建てた足・閉じた足・大きさを1件ずつ照合する"""
import numpy as np,pandas as pd,base,r100
from zoneinfo import ZoneInfo
from datetime import datetime,timedelta,timezone
dff,D,U,V,W=base.get();S=r100.make(D);NY=ZoneInfo('America/New_York');B=[]
def label(ms): return (datetime.fromtimestamp(ms/1000,timezone.utc).astimezone(NY).replace(tzinfo=None)+timedelta(hours=7)).date()
hour={};lab={}
for k in D:
    L=[]
    for m in D[k]['ms']:
        h=int(m)//3600000
        if h not in hour: hour[h]=label(h*3600000)
        L.append(hour[h])
    lab[k]=L
close,cnt={}, {}
for k in('old','22','now'):
    for q,c in zip(lab[k],D[k]['C']): close[q]=float(c);cnt[q]=cnt.get(q,0)+1
day=[q for q in sorted(close) if cnt[q]>=60 and q.weekday()<5];px=[close[q] for q in day]
def dec(L):
    a=2/(L+1);ly=[np.log(x) for x in px];num=den=0.;e=[]
    for x in ly: num=num*(1-a)+x;den=den*(1-a)+1;e.append(num/den)          # 重みをそろえた指数平均
    out={}
    d=[None]+[e[i]-e[i-1] for i in range(1,len(e))]
    for i in range(len(day)-1):
        if i<250: continue
        q=np.array(d[i-249:i+1],float);z=max(-3.,min(3.,(d[i]-q.mean())/q.std(ddof=1)));p=.6*(z+3)/6+.4*(1. if px[i]>px[i-50] else 0.);out[day[i+1]]=((p-.5)/.5 if p>=.52 and d[i]>0 else 0.,1-p<=.5)
    return out
tot={k:np.zeros(len(D[k]['ms'])) for k in D};bad=0
for L in(5,10,20):
    R=dec(L)
    for k in D:
        C=D[k]['C'];N=np.nan_to_num(D[k]['N']);pos=0.;T=[];o=np.zeros(len(C))
        for i in range(1,len(C)):
            if lab[k][i]!=lab[k][i-1] and lab[k][i] in R:
                sz,ok=R[lab[k][i]]
                if pos: 
                    nd+=1
                    if nd==30 or not ok: pos=0.
                elif sz>0 and N[i]>0: pos=sz/N[i];e0=top=float(C[i-1]);r=float(N[i]);nd=0
            o[i]=pos
            if pos:
                top=max(top,float(C[i]))
                if C[i]<=max(e0-2*r,top-1.5*r): pos=0.
        tot[k]+=o/3
for k in D:
    a,b=tot[k],S[k];x=np.flatnonzero(~np.isclose(a,b,rtol=1e-9,atol=1e-15));print(k,'足',len(a),'食い違う足',len(x),'持っている足',int((a>0).sum()),int((b>0).sum()),'変更の数',int((np.diff(a)!=0).sum()),int((np.diff(b)!=0).sum()))
    if len(x): print(pd.to_datetime(D[k]['ms'][x[:3]],unit='ms'),a[x[:3]],b[x[:3]])
print('終了')
