"""検査3: 方向の情報が偶然か。"""
from fund import *
A=Data('2025-12-31 23:59');q=triggers(A);H=dirs(A.D,A);dr,_=intraday(H,A,q.ei.values);day=pd.DatetimeIndex(A.day[q.ei]);ud,ix=np.unique(day,return_inverse=True);yr=day.year.values
for tp in(6,10):
    b=A.bt(q.ei.values,q.d.values,float(tp),tp=float(tp),xi=q.xi.values,ov=True);p=b.pnl.values*10;assert len(p)==len(q)
    # 日ごとの「買いシグナルの平均 − 売りシグナルの平均」。方向の情報 = 方向×この差
    def daily(m): 
        s=np.bincount(ix[m],p[m],len(ud));n=np.bincount(ix[m],minlength=len(ud));return s,n
    bs,bn=daily(q.d.values>0);ss,sn=daily(q.d.values<0);yd=pd.DatetimeIndex(ud).year.values
    def score(v,m):  # v: 日の向き。順−逆 のpips
        f=np.where(v>0,bs,np.where(v<0,ss,0));fn=np.where(v>0,bn,np.where(v<0,sn,0));g=np.where(v>0,ss,np.where(v<0,bs,0));gn=np.where(v>0,sn,np.where(v<0,bn,0));return f[m].sum()/fn[m].sum()-g[m].sum()/gn[m].sum(),f[m].sum()/fn[m].sum(),g[m].sum()/gn[m].sum()
    V={c:pd.Series(dr[c].values).groupby(ix).median().round().values for c in dr};V['常時買い']=np.ones(len(ud))   # 日の代表の向き(シグナル時刻の中央値)
    de=(yd>=2023)&(yd<2025);oo=yd==2025;al=yd>=2023;r=np.random.default_rng(0);sh=r.integers(20,len(ud)-20,500);mx={k:np.max([[score(np.roll(V[c],s),m)[0] for s in sh] for c in dr],axis=0) for k,m in(('設計',de),('全期間',al))}
    print(f'■利確{tp}$ 損切り{tp}$ 全シグナル{len(q)} 平均{p.mean():+.2f}pips')
    for c,v in V.items():
        o=f'  {c:6s}'
        for n,m in(('設計',de),('2025',oo),('全期間',al)):
            x=score(v,m);R=np.array([score(np.roll(v,s),m)[0] for s in sh]) if c in dr else np.zeros(1);o+=f' | {n} 順{x[1]:+.2f} 逆{x[2]:+.2f} 差{x[0]:+.2f} ずらしで実際以上{(R>=x[0]).mean()*100:.1f}%'+(f' 10通りの最大で{(mx[n]>=x[0]).mean()*100:.1f}%' if n in mx and c in dr else '')
        print(o)
