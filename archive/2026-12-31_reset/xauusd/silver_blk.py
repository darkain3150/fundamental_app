"""T013 銀の行き過ぎ→金の戻り。近い升をまとめて1本の持ち高にし、日付の入れ替えと比べる。1分空けて入り、引け前23:30に出る。往復0.4$。"""
from eng import *
A=Data('2025-12-31 23:59');D=A.D;days=D.index[D.index>='2023-01-20'];n=len(days);yr=days.year.values;atr=D.atr.reindex(days).values
def G(z,ms,off,me):
    x=pd.read_parquet(S+z+'_u.pq').set_index('srv').o;x=x[~x.index.duplicated()][:'2025-12-31 23:59'];k=days.values[:,None]+pd.to_timedelta(np.array(ms)+off,unit='m').values[None,:];return x.reindex(pd.DatetimeIndex(k.ravel()),method=me,tolerance=pd.Timedelta('10min')).values.reshape(n,-1)
M=np.arange(60,1411,30);g,a=G('XAUUSD',M,0,'ffill'),G('XAGUSD',M,0,'ffill');e=G('XAUUSD',M,1,'bfill');ix={x:i for i,x in enumerate(M)}
z=lambda x:np.clip(x/pd.Series(x).rolling(60,min_periods=20).std().shift().values,-4,4)
Ts={'欧州 10:00-14:30':range(600,871,30),'米国 15:30-20:00':range(930,1201,30),'米国前半 15:30-17:30':range(930,1051,30),'米国後半 18:00-20:00':range(1080,1201,30)};Ks={'2-4時間':(120,180,240),'6-10時間':(360,420,480,540,600),'全部':(120,180,240,360,420,480,540,600)}
s1=lambda x:x.mean()/x.std()*252**.5
def daily(Tw,Kw,perm=None):
    P={};out=np.zeros((n,3));c=0
    for T in Tw:
        f=(e[:,ix[1410]]-e[:,ix[T]])/atr
        for K in Kw:
            if T-K<60: continue
            j,i=ix[T-K],ix[T];s=z(np.log(a[:,i]/a[:,j]))-z(np.log(g[:,i]/g[:,j]));s=s if perm is None else s[perm];c+=1
            for q,d in((0,-np.clip(s,0,2)),(1,np.clip(-s,0,2))): out[:,q]+=np.nan_to_num(d*f-np.abs(d)*.4/atr)
    out[:,2]=out[:,0]+out[:,1];return out/c
r=np.random.default_rng(0)
def pm():
    p=np.arange(n)
    for y in(2023,2024,2025): k=np.flatnonzero(yr==y);p[k]=r.permutation(k)
    return p
R={}
for tn,T in Ts.items():
    for kn,K in Ks.items():
        d=daily(T,K);R[tn,kn]=d;w=np.array([[[s1(q[yr==y,i]) for y in(2023,2024,2025)] for i in range(3)] for q in [daily(T,K,pm()) for _ in range(150)]]).min(2)
        for i,nm in enumerate(('銀が強い後の売り','銀が弱い後の買い','両方')):
            v=[s1(d[yr==y,i]) for y in(2023,2024,2025)];print(f'{tn:18s} {kn:8s} {nm:8s} '+' '.join(f'{x:+.2f}' for x in v)+f' | 3年の最小 {min(v):+.2f} 入れ替えで同等以上 {(w[:,i]>=min(v)).mean()*100:.0f}%')
pd.DataFrame({'銀売り':R['米国 15:30-20:00','全部'][:,0]},days).to_pickle(S+'silver_blk.pkl')
