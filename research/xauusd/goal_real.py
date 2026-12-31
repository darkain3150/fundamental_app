"""T012 実際の流れに到達型ロットを当てる。履歴1本+並べ替え(10日の塊、実力の割引つき)。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from fund import *
    from base3 import load
    from goal import *
    from events import events,blocked
A,e=load();D=A.D;dy=pd.DatetimeIndex(A.day);Q=pd.read_pickle(S+'streams.pkl');days=Q.index;ev=events()
def mtm(s):
    """日ごとの時価で損益を分ける(日またぎ用)。R単位。"""
    z=e[e.s==s];b=A.bt(z.ei.values,z.d.values,z.sl.values,tr=z.tr.values,xi=z.xi.values);cl=A.D.c;o=pd.Series(0.,A.D.index)
    for i,x,d,pn,sl in zip(b.ei,b.x,b.d,b.pnl,b.sl):
        a,c=dy[i],dy[x];w=cl[a:c];ent=A.o[i]+(.35 if d>0 else -.05)
        if a==c: o[a]+=pn/sl;continue
        v=np.r_[d*(w.values[:-1]-ent),pn]/sl;o[w.index]+=np.diff(np.r_[0,v])
    return o
# 休場中のPAXG: 23:59→翌1:00台の再開までの動きと、再開16分後からの金
pq=pd.read_parquet(S+'ext4/PAXGUSDT.pq').set_index('srv').c;pq=pq[~pq.index.duplicated()];o1=pd.Series(A.o,A.t);r=[]
prev=None
for d in days:
    k=np.searchsorted(A.t,np.datetime64(d));
    if k==0 or k+300>=len(A.t): continue
    t0,t1=pd.Timestamp(A.t[k-1]),pd.Timestamp(A.t[k]);pa=pq.asof(t1)/pq.asof(t0)-1;ga=A.o[k]/A.c[k-1]-1;w=(t1-t0)>pd.Timedelta('1D');f=[(A.o[k+16+h]-A.o[k+16])/D.atr[d] for h in(60,240)];r.append((d,w,pa,ga,pa-ga,*f))
r=pd.DataFrame(r,columns=['d','週末','PX','窓','PX-窓','先60','先240']).dropna()
print('休場中のPAXGと再開16分後からの金(相関×100、t)');
for w,g in r.groupby('週末'): print('  週末' if w else '  平日',' '.join(f'{a}→{b}: '+'/'.join(f"{x[a].corr(x[b])*100:+.0f}(t{x[a].corr(x[b])*len(x)**.5:+.1f})" for _,x in g.groupby(g.d.dt.year)) for a in('PX','PX-窓') for b in('先60','先240')))
print('PXの窓と金の窓の相関',r.groupby(['週末',r.d.dt.year]).apply(lambda x:x.PX.corr(x.窓)).round(2).to_dict())
g_=r[r.週末].set_index('d');zz=(g_['PX-窓']/g_['PX-窓'].rolling(26,min_periods=8).std().shift()).clip(-2,2);cs=(.4/D.atr.reindex(g_.index))
for nm,zq in(('PX-窓',zz),('金の窓だけ',(g_['窓']/g_['窓'].rolling(26,min_periods=8).std().shift()).clip(-2,2)),('PXだけ',(g_['PX']/g_['PX'].rolling(26,min_periods=8).std().shift()).clip(-2,2))):
    for hz in('先60','先240'): st_=(-zq*g_[hz]-zq.abs()*cs).dropna();print('  週末の逆へ',nm,hz,' '.join(f"{y}: {x.mean():+.3f}ATR(t{x.mean()/x.std()*len(x)**.5:+.1f} n{len(x)})" for y,x in st_.groupby(st_.index.year)))
Q['週末PXの戻り']=(-zz*g_['先240']-zz.abs()*cs).reindex(days).fillna(0)
from box_net import *
import box_buy as bb
Q['箱']=pd.Series(pnl(bb.hold(bb.p,1.)),bb.D).reindex(days).fillna(0);Q['E5']=mtm('C2').reindex(days).fillna(0);Q['C2L']=mtm('C2L').reindex(days).fillna(0)
base=['上海の朝の戻り','銀の行き過ぎの戻り','C1C3C4 材料一致は3倍','箱'];s1=lambda v:v.mean()/v.std()*252**.5
def U(c,w=None):
    X=Q[c];s=X.rolling(120,min_periods=30).std().shift().replace(0,np.nan);u=(X/s).loc['2023-04-01':].fillna(0)
    u=(u*(w or 1)).sum(axis=1);return u/u.rolling(120,min_periods=20).std().shift().fillna(u.iloc[:60].std())
rng=np.random.default_rng(0)
for nm,c in(('当日のみ',base),('当日+週末PX',base+['週末PXの戻り']),('当日+夜の買い',base+['週末PXの戻り','E5']),('当日+夜+中期',base+['週末PXの戻り','E5','C2L'])):
    u=U(c);nd=u.groupby(u.index.to_period('M')).size().values;print(f'■{nm} シャープ{s1(u):.2f}',{y:round(s1(u[u.index.year==y]),2) for y in(2023,2024,2025)},f'{len(nd)}か月')
    for L in(.045,.06):
        for cap in(.01,.0125,.015):
            M,lo,dq=path(u.values,nd,L,cap,.0205,.065,.03,z_,cdf,0,1);j=judge(M);o=f'  下限{L*100:.1f} 上限{cap*100:.2f}: 達成{j[0]*100:.0f}% 平均{j[1]*100:+.2f}% マイナス連続{int(j[2])} 0.x連続{int(j[3])} 最低{(lo-1)*100:.1f}%'
            for h in(1.,.7):
                x=u.values-u.mean()*(1-h);n=len(x);a=[]
                for _ in range(1500):
                    i=(rng.integers(0,n,n//10+1)[:,None]+np.arange(10)).ravel()[:n]%n;m_,l_,q_=path(x[i],nd,L,cap,.0205,.065,.03,z_,cdf,0,1);k=judge(m_);a.append((k[0]>=.85,k[2]+k[3]==0,k[0]>=.85 and k[2]+k[3]==0,k[0]))
                a=np.array(a,float).mean(0);o+=f' | 並べ替え(実力×{h}) 達成平均{a[3]*100:.0f}% 8.5割{a[0]*100:.0f}% 連続なし{a[1]*100:.0f}% 両方{a[2]*100:.0f}%'
            print(o)
Q.to_pickle(S+'streams2.pkl')
