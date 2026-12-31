"""T013 合成と到達型ロット。IVの比での増減は、しきい値を過去だけ(直近250日の中央値)で決める。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from gvz import *
    from goal import path,judge,z_,cdf
Q['投げの連鎖']=pd.read_pickle(S+'casc.pkl').reindex(Q.index).fillna(0)
g2=pd.read_pickle(S+'silver_blk.pkl')
R=(imp/a20).reindex(Q.index);md=R.rolling(250,min_periods=60).median().shift();W=pd.Series(np.where(R.isna()|md.isna(),1.,np.where(R>md,1.5,.5)),Q.index)
base=['上海の朝の戻り','銀の行き過ぎの戻り','C1C3C4 材料一致は3倍','箱'];rng=np.random.default_rng(0)
def U(c,w):
    x=Q[c];s=x.rolling(120,min_periods=30).std().shift().replace(0,np.nan);k=np.array([.5 if a=='投げの連鎖' else 1. for a in c]);u=((x/s).loc['2023-04-01':].fillna(0)*k).sum(axis=1)*(w.loc['2023-04-01':] if w is not None else 1);return u/u.rolling(120,min_periods=20).std().shift().fillna(u.iloc[:60].std())
for nm,c,w in(('当日のみ',base,None),('+投げ',base+['投げの連鎖'],None),('+IV',base,W),('+投げ+IV',base+['投げの連鎖'],W),('+投げ+IV+夜+中期',base+['投げの連鎖','E5','C2L'],W)):
    u=U(c,w);nd=u.groupby(u.index.to_period('M')).size().values;x=u.values;M,lo,_=path(x,nd,.06,.0125,.0205,.065,.03,z_,cdf,0,1);j=judge(M);a=[];n=len(x)
    for _ in range(1500):
        i=(rng.integers(0,n,n//10+1)[:,None]+np.arange(10)).ravel()[:n]%n;q=judge(path(x[i],nd,.06,.0125,.0205,.065,.03,z_,cdf,0,1)[0]);a.append((q[0],q[0]>=.85 and q[2]+q[3]==0))
    a=np.mean(a,0);print(f'{nm:16s} シャープ{s1(u):.2f} '+' '.join(f'{y}:{s1(u[u.index.year==y]):+.2f}' for y in(2023,2024,2025))+f' | 達成{j[0]*100:.0f}% 平均{j[1]*100:+.2f}% マイナス連続{int(j[2])} 0.x連続{int(j[3])} 最低{(lo-1)*100:.1f}% | 並べ替え 達成{a[0]*100:.0f}% 合格{a[1]*100:.1f}%')
print('IVの増減を「C1C3C4」と「銀の戻り」だけに当てる(効くと分かった後に選んだので、良く出る側)')
for lo_ in(.5,0.):
    z=np.where(R.isna()|md.isna(),1.,np.where(R>md,1.5,lo_));q0=Q[base].copy()
    for a in('C1C3C4 材料一致は3倍','銀の行き過ぎの戻り'): x=Q[a];sd=x.rolling(120,min_periods=30).std().shift();print('  単独',a,f'低い時{lo_}倍',' '.join(f'{y}:{s1(x[x.index.year==y]):+.2f}→{s1((x*z)[x.index.year==y]):+.2f}' for y in(2023,2024,2025)))
    for a in('C1C3C4 材料一致は3倍','銀の行き過ぎの戻り'): Q[a]=Q[a]*z
    for nm,c in(('当日',base+['投げの連鎖']),('当日+夜+中期',base+['投げの連鎖','E5','C2L'])):
        u=U(c,None);nd=u.groupby(u.index.to_period('M')).size().values;x=u.values;n=len(x);M,l_,_=path(x,nd,.06,.0125,.0205,.065,.03,z_,cdf,0,1);j=judge(M);a=[]
        for _ in range(1000):
            i=(rng.integers(0,n,n//10+1)[:,None]+np.arange(10)).ravel()[:n]%n;q=judge(path(x[i],nd,.06,.0125,.0205,.065,.03,z_,cdf,0,1)[0]);a.append(q[0]>=.85 and q[2]+q[3]==0)
        print(f'  低い時{lo_}倍 {nm} シャープ{s1(u):.2f} '+' '.join(f'{y}:{s1(u[u.index.year==y]):+.2f}' for y in(2023,2024,2025))+f' 達成{j[0]*100:.0f}% 平均{j[1]*100:+.2f}% マイナス連続{int(j[2])} 0.x連続{int(j[3])} 並べ替え合格{np.mean(a)*100:.1f}%')
    Q[base]=q0
