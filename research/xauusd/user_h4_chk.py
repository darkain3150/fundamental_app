"""T046の厳しい確認(2023年1〜2月はEMAの準備で取引できないので、月の判定は2023年3月からの34か月): ①why.gate ②1分単位の口座(36か月、リスク0.3〜2.5%、区切り4通り、1分遅れ、値を1つ変えた近傍) ③別に書いた計算との照合 ④取引の並べ替え"""
from user_h4 import *
import inspect,user_ch;from numba import njit
src=inspect.getsource(user_ch.acct.py_func if hasattr(user_ch.acct,'py_func') else user_ch.acct);src=src[src.index('def acct'):]
assert src.count('dd=max(dd,1-E/hi)')==1;src=src.replace('dd=max(dd,1-E/hi)','dd=max(dd,1-E/1e7)')   # 初期資金からの落ち込みに変える
exec(src);acct2=njit(acct)
i0=int(np.flatnonzero(dm>=0)[0])
def ac(T,r): return acct2(o,h,l,c,T.側.values,T.i.values,T.k.values,T.入.values,T.出.values,T.R.values,r,0.,user_ch.newd,user_ch.newm,.3,i0)
con=lambda b:int((b[1:]&b[:-1]).sum())
def row(T,r):
    m,L,p,dd,wd,wy,k,cl=ac(T,r);m=m[2:];n_=m<0;z=(m>=0)&(m<.01);return dict(リスク=round(r*100,2),失格=wy,月=len(m),達成=round((m>=.02).mean()*100),平均=round(m.mean()*100,2),マイナス=int(n_.sum()),マイナス連続=con(n_),小月連続=con(z),混在連続=con(n_|z),最悪月=round(m.min()*100,1),初期比の落込=round(dd*100,1),日次=round(wd*100,1)),m
ok=lambda d:d['失格']==0 and d['マイナス連続']==0 and d['小月連続']==0 and (d['達成']>=85 or d['平均']>=2)
lim=lambda d:d['初期比の落込']<=7 and d['日次']<=3.5 and d['リスク']<=3
RS=np.arange(.003,.0251,.0005)
if __name__=='__main__':
    T,D=run();s=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':];print('①gate',why.gate(s(D),s(run(delay=1)[1])));print('  区切り別',[why.gate(s(run(off=k)[1]))['候補'] for k in(1,2,3)])
    m=pd.Series((T.損益/T.R).values).groupby(t[T.k].to_period('M')).sum();print('月ごとの決済R',{str(a):round(b,1) for a,b in m.items()});print('  1月〜最初の取引',t[T.i.iloc[0]])
    for r_ in(.01,.0125,.014):
        m_=row(T,r_)[1];print('月次% リスク',r_*100,dict(zip([str(x) for x in pd.period_range('2023-03','2025-12',freq='M')],np.round(m_*100,1).tolist())))
    print('②口座 指定どおり');X=[row(T,r)[0] for r in RS];print(pd.DataFrame(X)[8:28].to_string(index=False))
    for nm,a in {'指定どおり':{},'1分遅れ':dict(delay=1),**{f'区切り+{k}h':dict(off=k) for k in(1,2,3)},'N=18':dict(N=18),'N=19':dict(N=19),'N=21':dict(N=21),'N=22':dict(N=22),'SL1.8':dict(SL=1.8),'SL2.2':dict(SL=2.2),'RR1.8':dict(RR=1.8),'RR2.2':dict(RR=2.2),'EMAなし':dict(ema=False)}.items():
        T1=run(**a)[0];X=[row(T1,r)[0] for r in RS];b=[d for d in X if lim(d)];e={a:float(x) for a,x in max(b,key=lambda d:d['平均']).items()} if b else None;print(f'  {nm}: 基準を満たすリスク',[float(d['リスク']) for d in X if ok(d)],'そのうち内部上限内',[float(d['リスク']) for d in X if ok(d) and lim(d)],'| 上限内で平均最大',e)
    q=pd.DataFrame(dict(o=o,h=h,l=l,c=c),index=t);B=q.resample('4h',origin='start_day').agg(dict(o='first',h='max',l='min',c='last')).dropna();pc=B.c.shift();A=pd.concat([B.h-B.l,(B.h-pc).abs(),(B.l-pc).abs()],axis=1).max(axis=1).rolling(20).mean();E=B.c.ewm(span=200,adjust=False).mean();E[:199]=np.nan
    sg=B.index[(B.c>B.h.rolling(20).max().shift())&(B.c>E)&A.notna()];free=t[0];R_=[]
    for x in sg:
        i=t.searchsorted(x+pd.Timedelta(hours=4));i=int(ENT[i]) if i<n else n
        if i>=n or t[i]<=free or no[i]: continue
        e=o[i]+.35;d=2*A[x];hi=np.flatnonzero(h[i:]>=e+2*d);lo=np.flatnonzero(l[i:]<=e-d);a=hi[0] if len(hi) else 10**9;b=lo[0] if len(lo) else 10**9
        if min(a,b)==10**9: break
        k=i+min(a,b);R_.append((i,k,2*d if a<b else (min(o[k],e-d) if k>i else e-d)-.05-e));free=t[k]
    R_=[r for r in R_ if dm[r[0]]>=0];print('③別の計算 件数',len(R_),len(T),'入る位置の一致',sum(x[0]==y for x,y in zip(R_,T.i)),'出る位置の一致',sum(x[1]==y for x,y in zip(R_,T.k)),'損益の差の最大$',round(max(abs(x[2]-y) for x,y in zip(R_,T.損益)),6))
    g=np.random.default_rng(1);mon=t[T.k].to_period('M');cnt=pd.Series(1,index=mon).groupby(level=0).sum().reindex(pd.period_range('2023-03','2025-12',freq='M'),fill_value=0).values;r=(T.損益/T.R).values
    for f in(.01,.0125,.015,.02):
        z=[]
        for _ in range(3000):
            y=r[g.integers(0,len(r),len(r))];EQ=1.;M=[];lo=1.;j=0
            for c_ in cnt:
                if EQ>=1.1: EQ=1.
                s0=EQ
                for _ in range(c_): EQ*=1+f*y[j];j+=1;lo=min(lo,EQ)
                M.append(EQ/s0-1)
            M=np.array(M);n_=M<0;z_=(M>=0)&(M<.01);z.append((con(n_)==0,con(n_)+con(z_)==0,M.mean()>=.02,con(n_)+con(z_)==0 and M.mean()>=.02,lo<.9))
        print(f'④取引を引き直し3000通り(決済ベース、リスク{f*100}%): マイナス月の連続なし/両方の連続なし/平均2%以上/基準を満たす/初期比10%割れ',np.round(np.mean(z,axis=0)*100,1))
