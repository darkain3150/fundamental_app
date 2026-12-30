import numpy as np,pandas as pd;S='/tmp/claude-0/s/676557179081/scratchpad';DR=(S+'/y24',S+'/y25',S);rng=np.random.default_rng(0);np.set_printoptions(linewidth=200)
def dc(m):return m-m.mean(1,keepdims=True)-m.mean(0,keepdims=True)+m.mean()
for tf in(60,240):
    R=[pd.read_pickle(f'{d}/states{tf}.pkl') for d in DR];nm=R[0][0];M=[r[1][0][0] for r in R];C=[r[1][1][0] for r in R];G=[dc(m) for m in M];K=len(nm);off=~np.eye(K,dtype=bool);print('\n== states',tf)
    for y,m,c,g in zip((2024,2025,2026),M,C,G):
        pm=[g[np.arange(K),rng.permutation(K)].mean() for _ in range(5000)];print(y,'all %.4f diag %.4f coin %.4f | diagonal extra %.4f p %.4f | coin-side diagonal extra %.4f'%(m.mean(),np.diag(m).mean(),c.mean(),np.diag(g).mean(),(np.array(pm)>=np.diag(g).mean()).mean(),np.diag(dc(c)).mean()))
    print('yearly rank corr: entry avg',[round(pd.Series(M[a].mean(1)).corr(pd.Series(M[b].mean(1)),method='spearman'),2) for a,b in((0,1),(1,2),(0,2))],'exit avg',[round(pd.Series(M[a].mean(0)).corr(pd.Series(M[b].mean(0)),method='spearman'),2) for a,b in((0,1),(1,2),(0,2))],'pair residual off-diag',[round(np.corrcoef(G[a][off],G[b][off])[0,1],2) for a,b in((0,1),(1,2),(0,2))])
    W=[r[1][0][2] for r in R];N_=[r[1][0][1] for r in R]
    t=lambda w:w.sum(-1)/np.sqrt((w**2).sum(-1)+1e-12)
    tr=t(np.concatenate(W[:2],-1));te=t(W[2]);o=np.argsort(-tr.ravel())[:8];print('best 8 cells chosen on 2024+25 -> 2026; cells with t>2 in 24+25:',(tr>2).sum(),'of',K*K,'; of them t>1 in 2026:',((tr>2)&(te>1)).sum())
    for x in o:i,j=divmod(x,K);print(f"  in: {nm[i]:44s} out: {nm[j]:44s} t {tr[i,j]:+.1f} mean {M[0][i,j]:+.3f} {M[1][i,j]:+.3f} -> 2026 {M[2][i,j]:+.3f} t {te[i,j]:+.1f} days {R[0][1][0][3][i,j]:.1f} n/mo {N_[1][i]/12:.0f}")
    print('own exit:');dd=pd.DataFrame({'state':nm}|{f'{y}':np.diag(m) for y,m in zip((2024,2025,2026),M)}|{'t all':np.diag(t(np.concatenate(W,-1)))}|{'extra':np.mean([np.diag(g) for g in G],0)});print(dd.sort_values('t all',ascending=False).round(3).to_string(index=False))
