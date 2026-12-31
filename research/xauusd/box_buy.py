"""T011 箱の買いの合意を、売買回数を抑えて使う形の頑健性。帯の幅は直前20日の標準偏差×倍率(先読みなし)。配分は値幅の逆数(過去だけ)。"""
from box_net import *
from crit import txt
from events import events,blocked
b_=sg>0;nd=len(D);MM=[np.load(S+f'pos_{a}_{v}.npy')[:,b_] for a,v in V];p=np.zeros(len(t));dd=ds;ym=(t.year*12+t.month).values
U=[M*dp[:,None] for M in MM];Ud=[np.array([daily(u[:,i]) for i in range(u.shape[1])]).T for u in U];dym=(D.year*12+D.month).values
for c in sorted(set(ym)):
    h=(dym<c)&(dym>=c-12)
    if h.sum()<40: continue
    z=ym==c
    for M,u in zip(MM,Ud): s_=u[h].std(0);p[z]+=M[z]@np.where(s_>0,1/np.maximum(s_,1e-9),0)
blk=blocked(t.values,events());sd=pd.Series(np.where(p!=0,p,np.nan)).rolling(1920,min_periods=300).std().shift().values
def hold(p,k,lag=0):
    q=np.zeros(len(p));c=0.;x=np.r_[np.zeros(lag),p[:len(p)-lag]] if lag else p
    for i in range(len(p)):
        end=i+1==len(p) or ds[i+1]!=ds[i]
        if x[i]==0 or end or (i and ds[i]!=ds[i-1]): c=0.
        elif abs(x[i]-c)>k*sd[i] and not(blk[i] and abs(x[i])>abs(c)): c=x[i]
        q[i]=c
    return q
hr=(t.hour>=2)&(t.hour<21);al=np.where(hr,1/np.nan_to_num(vol,nan=np.inf),0.);ra=pnl(al)
if __name__=='__main__':
    print('常に買い',{y:round(sh(ra,m),2) for y,m in Y.items()});R={}
    for k in(0,.25,.5,.75,1.,1.25,1.5,2.):
        for lag in(0,1):
            r=pnl(hold(p,k,lag));R[k,lag]=r;o=f'帯{k:<4} 遅れ{lag}足 '
            for y,m in Y.items():
                m=m&(D>='2023-04-01');B=np.cov(r[m],ra[m]);e=r[m]-B[0,1]/B[1,1]*ra[m];o+=f' | {y} {sh(r,m):+.2f} 上昇分を除く{e.mean()/e.std()*252**.5:+.2f}'
            print(o)
    Q=pd.read_pickle(S+'streams.pkl');X=Q[['上海の朝の戻り','銀の行き過ぎの戻り','C1C3C4 材料一致は3倍']].copy()
    for k in(.5,1.,1.5):
        X['箱']=pd.Series(R[k,0],D).reindex(X.index).fillna(0);s=X.rolling(120,min_periods=40).std().shift();u=(X/s).loc['2023-07-01':].fillna(0).sum(axis=1);m=u.groupby(u.index.to_period('M')).sum();x=m/m.mean()*.02;s1=lambda v:v.mean()/v.std()*252**.5
        print(f'合成(帯{k}) シャープ{s1(u):.2f} 23下{s1(u[:"2023"]):.2f} 24{s1(u["2024"]):.2f} 25{s1(u["2025"]):.2f} 月平均2%にそろえ: マイナス月{(x<0).sum()}/{len(x)} 最悪{x.min()*100:.1f}% {txt(x)}')
