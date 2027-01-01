"""166巡目: 大きく動いた日だけ、倍率型ETFの反動を取る。決めごとは TICK_RESULTS.md"""
import force165 as f,numpy as np
sr=f.sr;P5=np.load(f.M+'past_05.npz');LO=np.load(f.M+'late.npy').astype(float)
for fn in('lex_past.npz','lex_select.npz'):
    X=f.prep(f.open_(fn));c2=P5['W'][np.searchsorted(P5['ms'],X.ms)] if 'past' in fn else f.judge.cand2(X);wk=X.wk;P=[wk&(X.db==i) for i in range(3)]+[wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];a2=f.A12(X)[1];u=np.abs(a2*X.N);S=0.;print('==',fn)
    for h in(.25,.5,.75):
        w=np.where(u>=h,a2,0.);S=S+w/3;g,k=f.run(X,w);print('動き',h,'日数',int(((w!=0)&(np.r_[0,w[:-1]]==0)).sum()),'費用前',F(g),'費用後',F(g-k))
    g,k=f.run(X,S);r=F(g),F(g-k);base=f.bd(X,c2);q=.5*f.run(X,c2)[0][wk].std()/g[wk].std();n=lambda w:(lambda z:z[0]-z[1])(f.run(X,w));d=[a-b for a,b in zip(F(n(base+q*S)),F(n(base)))];print('3つの平均 費用前・後',*r,'5分遅れ',(lambda z:(F(z[0]),F(z[0]-z[1])))(f.run(X,S,LO)) if 'select' in fn else '(遅れの表は2015年から)','足した差',np.round(d,2).tolist())
