"""232巡目: 案2の損切りを、ティックで1件ずつ測る。a=今の形(次の足の始め+0.3秒) b=逆指値(気配が触れた0.3秒後)"""
import numpy as np,pandas as pd,glob,chk203 as c,rest203 as q
h=q.base();x=pd.read_pickle(c.BF);k,P,T,_=c.run((),x);N=h.N.reindex(k).values;T=T[(T.w!=2)&(T.X+1<len(k))&(T.E>0)].reset_index(drop=True);T['N']=N[T.E]
T=T[(T.N>0)&(T.ms>=pd.Timestamp('2023-01-31').value//10**6)].reset_index(drop=True);T['s']=k[T.E]*300000;T['f']=k[T.X+1]*300000;A=np.full(len(T),np.nan);B=A.copy();HT=A.copy();tail=None
F=sorted(f for f in glob.glob(c.W+'duka/npz/2*.npz') if '.tmp' not in f);hit={}
def rd(f):
    z=np.load(f);a,b=z['a'].astype(float),z['b'].astype(float);return z['t'].astype(np.int64),(a+b)/2000,np.maximum(a-b,q.P90[f.split('/')[-1][:4]])/2000
for f in F:
    t,m,g=rd(f)
    for j in np.flatnonzero((T.s<=t[-1])&(T.f+300000>=t[0])&np.isnan(A)):
        r=T.loc[j];p=r.D;u0=np.searchsorted(t,r.s);e0=t[u0]+300 if u0<len(t) and u0>0 else r.s
        if j not in hit:
            i=slice(np.searchsorted(t,e0+6000),np.searchsorted(t,r.f));v=np.flatnonzero(p*m[i]-g[i]<=p*r.sl)
            if len(v): w=min(np.searchsorted(t,t[i.start+v[0]]+300),len(t)-1);hit[j]=(p*m[w]-g[w]-.05,t[w])
        if r.f<=t[-1]:
            w=np.searchsorted(t,t[np.searchsorted(t,r.f)]+300);w=min(w,len(t)-1);A[j]=p*m[w]-g[w]-.05;B[j],HT[j]=hit.get(j,(A[j],np.nan))
T['d']=(B-A)/T.N*100;T['y']=pd.to_datetime(T.ms,unit='ms').dt.year;print('取引',len(T),'測れない',int(np.isnan(A).sum()),'逆指値が出た',len(hit),'損切りの取引',int((T.w==1).sum()),'利確の取引で先に切られた',int((T.w[list(hit)]==3).sum()),'約定の遅れの悪化(損切りとの差、値幅%) 平均・最大',[round(float(f((T.D*T.sl-B)[list(hit)]/T.N[list(hit)]*100)),2) for f in(np.nanmean,np.nanmax)])
g=lambda v:f'{len(v)}回 平均{v.mean():.3f} 合計{v.sum():.0f} ÷誤差{v.mean()/v.std()*len(v)**.5:.2f}'
T=T.dropna(subset=['d']);print({s:g(T.d[i]) for s,i in(('2023',T.y==2023),('24〜25',T.y.isin([2024,2025])),('選ぶ期間',T.y<2026),('2026',T.y==2026),('全部',T.y>0))});print('買い・売り',g(T.d[T.D>0]),g(T.d[T.D<0]))
