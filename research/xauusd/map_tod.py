"""T011 時刻×過去の動き×先の長さの地図。予測子=金/銀の金からのずれ/ドル円/前日/当日始値から。1分空けて測る。偶然=日付の入れ替え(同じ年の中)。"""
from eng import *
A=Data('2025-12-31 23:59');D=A.D;days=D.index[(D.index>='2023-01-20')];n=len(days);yr=days.year.values;atr=D.atr.reindex(days).values
def grid(z):
    u=pd.read_parquet(S+z+'_u.pq').set_index('srv');u=u[u.index<='2025-12-31 23:59'];x=u.o;x=x[~x.index.duplicated()]
    k=days.values[:,None]+pd.to_timedelta(np.arange(60,1431,5),unit='m').values[None,:];q=x.reindex(pd.DatetimeIndex(k.ravel()),method='ffill',tolerance=pd.Timedelta('10min')).values.reshape(n,-1);return q
m=np.arange(60,1431,5);G,Ag,J=grid('XAUUSD'),grid('XAGUSD'),grid('USDJPY')
g1=pd.read_parquet(S+'XAUUSD_u.pq').set_index('srv').o;g1=g1[g1.index<='2025-12-31 23:59'];ent=g1.reindex(pd.DatetimeIndex((days.values[:,None]+pd.to_timedelta(m+1,unit='m').values[None,:]).ravel()),method='bfill',tolerance=pd.Timedelta('5min')).values.reshape(n,-1)   # 1分後に入る
ix={x:i for i,x in enumerate(m)};lg=np.log
def z(x):   # 列ごとに年内で標準化しない。過去60日だけで割る
    s=pd.DataFrame(x).rolling(60,min_periods=20).std().shift().values;return np.clip(x/s,-4,4)
P={};pc=D.c.shift().reindex(days).values;ppc=D.c.shift(2).reindex(days).values
taus=[x for x in range(180,1291,30)]
for T_ in taus:
    i=ix[T_]
    for K in(15,30,60,120,240,480):
        if T_-K<60: continue
        j=ix[T_-K];r=z((G[:,i]-G[:,j])[:,None]/atr[:,None])[:,0];P[T_,f'金{K}']=r;s=z(lg(Ag[:,i]/Ag[:,j])[:,None])[:,0];P[T_,f'銀-金{K}']=s-r;P[T_,f'円{K}']=z(lg(J[:,i]/J[:,j])[:,None])[:,0]
    P[T_,'前日終値から']=z(((G[:,i]-pc)/atr)[:,None])[:,0]
P_={('前日',):z(((pc-ppc)/atr)[:,None])[:,0]}
Hs=(30,60,120,240,'引け')
def fut(T_,H):
    i=ix[T_];e=G[:,ix[1410]] if H=='引け' else G[:,ix[T_+H]] if T_+H<=1410 else None
    return None if e is None else (e-ent[:,i])/atr
rows=[]
for (T_,nm),p in P.items():
    for H in Hs:
        f=fut(T_,H)
        if f is not None: rows.append((T_,nm,H,p,f))
for T_ in taus:
    for H in Hs:
        f=fut(T_,H)
        if f is not None: rows.append((T_,'前日の動き',H,P_['前日',],f));rows.append((T_,'常に買い',H,np.ones(n),f))
X=np.array([r[3] for r in rows]).T;Fu=np.array([r[4] for r in rows]).T;lab=pd.DataFrame([r[:3] for r in rows],columns=['時刻','予測子','先'])
cst=np.array([r[1]=='常に買い' for r in rows])
def score(X,Fu):
    o=[]
    for y in(2023,2024,2025):
        k=yr==y;f=Fu[k];q=np.where(cst,f,(f-np.nanmean(f,0))*X[k]);o.append(np.nanmean(q,0)/np.nanstd(q,0)*np.sqrt(np.isfinite(q).sum(0)))
    return np.array(o)
t=score(X,Fu);lab[['t23','t24','t25']]=t.T;s=np.sign(t);lab['同符号の最小']=np.where((s==s[0]).all(0),np.abs(t).min(0),0)
sel=lambda t:np.where((np.sign(t)==np.sign(t[0])).all(0),np.abs(t).min(0),0)
r=np.random.default_rng(0);cn=[];mx=[];pool=[]
for _ in range(60):
    p=np.arange(n)
    for y in(2023,2024,2025): k=np.flatnonzero(yr==y);p[k]=r.permutation(k)
    a=sel(score(X[p],Fu))[~cst];cn.append([(a>=c).sum() for c in(1,1.3,1.6)]);mx.append(a.max());pool.append(np.abs(score(X[p],Fu)[:2].sum(0)/2**.5)[~cst])
cn=np.array(cn);a=lab['同符号の最小'].values[~cst];print('検査',len(a),'3年同符号で最小|t|が 1.0/1.3/1.6 以上の数: 実際',[(a>=c).sum() for c in(1,1.3,1.6)],'偶然の中央',np.median(cn,0),'偶然の95%点',np.percentile(cn,95,0),'最大 実際',a.max().round(2),'偶然の95%点',np.percentile(mx,95).round(2))
k=~cst;c=np.nanmean(np.array(pool));print('予測子ごとの 2年→2025年の符号一致率(|t23+t24|/√2≥1.5の所)');w=lab[k].assign(q=lambda x:(x.t23+x.t24)/2**.5,b=lambda x:x['予測子'].str.replace(r'\d+','',regex=True));w=w[w.q.abs()>=1.5];print(w.groupby('b').apply(lambda x:pd.Series(dict(n=len(x),一致=(np.sign(x.q)==np.sign(x.t25)).mean(),平均t25=(np.sign(x.q)*x.t25).mean()))).round(2).to_string())
print(lab[k].sort_values('同符号の最小',ascending=False).head(30).round(2).to_string(index=False));print('常に買い');print(lab[cst].sort_values('同符号の最小',ascending=False).head(12).round(2).to_string(index=False));lab.to_csv(S+'map_tod.csv',index=False)
