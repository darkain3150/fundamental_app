"""T010 独立な本数の実測と、全体の偶然との比較(日の符号を反転させた場合に、同じ成績の本数がどれだけ出るか)。"""
from box_an import *
T=pd.read_pickle(S+'boxT.pkl')
for nm,z in(('全部',T),('買い',T[T.s>0]),('売り',T[T.s<0])):
    X=z.pivot_table(index='day',columns='q',values='R',aggfunc='sum',fill_value=0.).values;C=np.corrcoef(X.T);w=np.linalg.eigvalsh(np.nan_to_num(C));w=w[w>0];n=C.shape[0];iu=np.triu_indices(n,1)
    print(f'{nm}: 本数{n} 日次相関の平均{np.nanmean(C[iu]):+.3f} 実質の独立本数(固有値の和^2/二乗和) {w.sum()**2/(w**2).sum():.0f} / 分散の9割を説明する成分 {(np.cumsum(w[::-1])/w.sum()<.9).sum()+1}')
r=np.random.default_rng(0)
for s,nm in((1,'買い'),(-1,'売り')):
    z=T[T.s==s];D=z.pivot_table(index='day',columns='q',values='R',aggfunc='sum',fill_value=0.);N=z.pivot_table(index='day',columns='q',values='R',aggfunc='size',fill_value=0)
    y=D.index.year<2025;X=D.values;m=N.values
    def t(X,m): mu=X.sum(0)/np.maximum(m.sum(0),1);e=X-m*mu;return mu*m.sum(0)/np.sqrt((e**2).sum(0)+1e-9)
    # 平均を0に直し、日ごとに同じ符号を掛ける(ロジック間の重なりを保つ)
    for p,k in(('設計',y),('2025',~y)):
        t0=t(X[k],m[k]);mu=X[k].sum(0)/np.maximum(m[k].sum(0),1);E=X[k]-m[k]*mu;q=[]
        for _ in range(300):
            g=r.choice([-1.,1.],k.sum())[:,None];q.append(np.r_[(t(E*g,m[k])>=2).sum(),t(E*g,m[k]).max()])
        q=np.array(q);print(f'{nm} {p}: t≥2の本数 {(t0>=2).sum()} / 偶然の中央{np.median(q[:,0]):.0f} 95%点{np.quantile(q[:,0],.95):.0f} | 最大t {t0.max():.2f} / 偶然の95%点{np.quantile(q[:,1],.95):.2f}')
    a,c=t(X[y],m[y]),t(X[~y],m[~y]);k=(a>=1.5);print(f'   設計t≥1.5の{k.sum()}本: 2025年プラス{(c[k]>0).mean()*100:.0f}%(全体{(c>0).mean()*100:.0f}%) 2025年t≥1.5 {(c[k]>=1.5).sum()}本')
