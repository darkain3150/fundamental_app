import sys;from port import *
fs=sys.argv[1:];G=pd.concat([pd.read_pickle(f'{S}/g_{m}.pkl') for m in fs],ignore_index=True);mc=list(range(1,10));R=G[mc].to_numpy();G['mean']=R.mean(1);G['npos']=(R>0).sum(1);G['hit4']=(R>=.04).sum(1);G['worst']=R.min(1);G['t']=R.mean(1)/np.maximum(R.std(1,ddof=1),1e-9)*3
print('configs',len(G),'worst day',G.wd.min().round(4),'min eq',G.min_eq.min().round(4),'max risk',G.risk.max().round(4))
for m,g in G.groupby('mode'):print(m,f"positive {100*(g['mean']>0).mean():.0f}% median {g['mean'].median():+.2%} best {g['mean'].max():+.2%} max months>=4%: {g.hit4.max()}")
ac=G.n>=8
for col in [c for c in('thr','quiet','tim','size','mg','fri') if c in G]:
    print(col,{str(a)+'/'+str(b):f'{x:+.2%}' for (a,b),x in G.groupby(['mode',col])['mean'].mean().items()})
c=[x for x in('mode','thr','quiet','tim','size','mg','fri','mean','t','npos','hit4','worst','pips','win','n') if x in G];print(G[ac].sort_values('mean',ascending=False)[c].head(8).round(4).to_string())
A=R[ac.to_numpy()]
for crit in('mean','t'):
    o=[];w=[]
    for i in range(9):
        z=np.delete(A,i,1);s=z.mean(1)/(1 if crit=='mean' else z.std(1,ddof=1)+.003);o.append(A[np.argsort(-s)[:1],i].mean());w.append(A[np.argsort(-s)[:20],i].mean())
    q=[]
    for i in range(3,9):z=A[:,:i];s=z.mean(1)/(1 if crit=='mean' else z.std(1,ddof=1)+.003);q.append(A[np.argmax(s),i])
    print(f'choose by {crit}: held-out month best-1 {np.mean(o):+.2%}',np.round(100*np.array(o),1),f'top-20 avg {np.mean(w):+.2%} | walk-forward Apr-Sep {np.mean(q):+.2%}',np.round(100*np.array(q),1))
