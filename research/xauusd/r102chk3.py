"""102巡目: 時刻の部分と流れの部分を、別のコード(時刻をキーにした辞書と普通の繰り返し)で組み直し、足ごとの持ち高を r101_sig.npz と照合する"""
import numpy as np,pandas as pd,base,r65,r100,rb_sig as g
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
from r64 import pnl
dff,D,U,V,W=base.get();_,A,t1,_=r65.picks();del A;NY=ZoneInfo('America/New_York');HALF=timedelta(minutes=30);print('時刻の形(考え方,枠,長さ)',t1)
def clock(d):
    ms=d['ms'];loc={};B=[]
    for m in ms:
        h=int(m)//1800000
        if h not in loc: loc[h]=datetime.fromtimestamp(h*1800,timezone.utc).astimezone(NY).replace(tzinfo=None)
        B.append(loc[h])
    px={};ok={}
    for i,m in enumerate(ms):
        if int(m)%1800000==0: px[B[i]]=float(d['O'][i]);ok[B[i]]=(d['st'][i]==0,float(d['N'][i]))
    def back(t,L):
        t-=L*HALF
        for _ in range(101):
            if t in px: return px[t]
            t-=HALF
        return None
    pos={}
    for a,slot,hold in t1:
        L=None if a<2 else (hold,48,336)[(a-2)//2]
        for t in px:
            if t.hour*2+t.minute//30!=slot or t.weekday()>4: continue
            free,N=ok[t]
            if not free or not N>0: continue
            if a<2: s=1. if a==0 else -1.
            else:
                p=back(t,L)
                if p is None: continue
                s=float((px[t]>p)-(px[t]<p))*(1 if a%2==0 else -1)
            for j in range(hold): pos[t+j*HALF]=pos.get(t+j*HALF,0.)+s/N/len(t1)
    return np.array([pos.get(b,0.) for b in B])
def flow(d):
    ms=d['ms'];C=d['C'];N=np.nan_to_num(d['N']);out=np.zeros(len(ms));E=[i for i in range(len(ms)-1) if int(ms[i])//1800000!=int(ms[i+1])//1800000];x=np.array([float(C[i]) for i in E])
    for n in (48,192,768,2304,5760):
        side=0;now=0.;r=np.zeros(len(ms))
        for q,i in enumerate(E):
            if side==1 and top-x[q]>=.5*wid or side==-1 and x[q]-top>=.5*wid: side=0;now=0.
            new=0
            if q>=n and N[i]>0: p=x[q-n:q];new=1 if x[q]>p.max() else -1 if x[q]<p.min() else 0
            if new and new!=side: side=new;wid=float(N[i]);top=x[q];now=side/wid
            elif side: top=max(top,x[q]) if side==1 else min(top,x[q])
            r[i+1:(E[q+1]+1 if q+1<len(E) else len(ms))]=now
        out+=r/5
    return out
cmp=lambda nm,a,b:print(nm,'足',len(a),'食い違う足',int((~np.isclose(a,b,rtol=1e-7,atol=1e-13)).sum()),'変更の数',int((np.diff(a)!=0).sum()),int((np.diff(b)!=0).sum()),flush=True)
R={}
for k in('22','now'): R[k]=(clock(D[k]),flow(D[k]));cmp(k+' 時刻',R[k][0],U[k]);cmp(k+' 流れ',R[k][1],V[k])
print('終了')
