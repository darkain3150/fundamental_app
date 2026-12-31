"""T011 箱からの取り出し=毎月、過去の実績だけで仮説ごとの配分を決め、全部を同時に小さく持つ(建玉は差し引き)。"""
from box_net import *
MM=[(k,np.load(S+f'pos_{k[0]}_{k[1]}.npy')) for k in V];ym=t.year*12+t.month;dym=(D.year*12+D.month).values
G_={k:np.array([daily(M[:,i]*dp-np.abs(np.diff(np.r_[0.,M[:,i]]))*.2) for i in range(len(L))]).T for k,M in MM};iv=np.nan_to_num(1/vol,posinf=0)
def wts(R,hs,how,s_):
    """R=過去の日次損益(日×仮説)。"""
    n=len(R);m=R.mean(0);sd=R.std(0)+1e-9
    if how=='均等': w=1/sd
    elif how=='縮小平均': z=m/sd*n**.5;gz=np.where(s_>0,z[s_>0].mean(),z[s_<0].mean());x=gz+(z-gz)*.4;w=np.maximum(x,0)/sd
    elif how=='上位1割': z=m/sd;w=np.where(z>=np.quantile(z,.9),1/sd,0)*(m>0)
    elif how=='分散最適': C=np.cov(R/sd,rowvar=False);C=.5*C+.5*np.eye(len(m));w=np.maximum(np.linalg.solve(C,m/sd),0)/sd
    return w
def alloc(keys,how,side,look=None,delay=0,cost=.2):
    k=sg!=0 if side=='両方' else sg>0 if side=='買い' else sg<0;s_=np.tile(sg[k],len(keys));R=np.concatenate([G_[q][:,k] for q in keys],1);P=[dict(MM)[q][:,k] for q in keys];nk=k.sum();p=np.zeros(len(t))
    for c in sorted(set(ym[(t.year>=2024)])):
        h=dym<c
        if look: h&=dym>=c-look
        w=wts(R[h],h.sum(),how,s_);z=ym==c;p[z]=sum(P[j][z]@w[j*nk:(j+1)*nk] for j in range(len(keys)))
    return p
if __name__=='__main__':
    q=int(sys.argv[1]);sets=[('15分・元',[(15,0)]),('15分・外側決済',[(15,1)]),('60分・外側決済',[(60,1)]),('全部',V)][q::2]
    for nm,ks in sets:
        for how in('均等','縮小平均','上位1割','分散最適'):
            for side in('買い','両方','売り'):
                p=alloc(ks,how,side);a=pnl(p,0.);r=pnl(p);b=pnl(p,band=1.);print(f'{nm:9s} {how:5s} {side} '+' '.join(f"{y} 前{sh(a,Y[y]):+.2f} 後{sh(r,Y[y]):+.2f} 帯{sh(b,Y[y]):+.2f}" for y in('24','25')))
