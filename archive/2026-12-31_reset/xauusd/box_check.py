"""先読みの検査(途中で切ったデータと全データで状態量・条件が一致するか)と、約定の再計算(別実装)。"""
from box import *
b=Box();F=b.F;bad={}
for cut in('2023-05-17 10:44','2023-11-08 03:29','2024-03-20 16:14','2024-06-12 14:14','2024-12-24 18:59','2025-07-09 21:29','2025-10-29 09:59'):
    q=Box(cut);n=len(q.F['c'])
    for k,x in q.F.items():
        if k in('t','day','bar','i0','i1'): continue
        u,v=np.asarray(x,float)[-3:],np.asarray(F[k],float)[n-3:n]
        if not np.allclose(u,v,rtol=1e-6,atol=1e-6,equal_nan=True): bad.setdefault(k,[]).append((cut,u,v))
    for i,(z,w) in enumerate(zip(q.th,b.th)):
        for g in('en','ex','st','tr','px'):
            if not np.allclose(z[g][-3:].astype(float),w[g][n-3:n].astype(float),rtol=1e-6,equal_nan=True): bad.setdefault(z['nm']+g,[]).append(cut)
print('先読みの疑い',{k:v[:1] for k,v in bad.items()} or 'なし')
R=pickle.load(open(S+'box.pkl','rb'));A=b.A;r=np.random.default_rng(1);ks=list(R);er=0;c=0
for w in r.choice(len(ks),60,replace=False):
    i,j=ks[w];z=b.th[i];s=z['sg'];q=b.sc[z['f']][j];ex=z['ex']|(q[2] if s>0 else q[3])
    for t in R[i,j][r.choice(len(R[i,j]),min(8,len(R[i,j])),replace=False)]:
        sb,en,xt,pnl,rk=int(t[0]),int(t[1]),int(t[2]),t[3],t[4];assert z['en'][sb] and q[1][sb] and A.t[en]>=np.datetime64(F['t'][sb]+pd.Timedelta('15min'))
        e=(A.o[en]+(.35 if s>0 else -.05)) if z['md']==0 else (z['st'][sb]+s*rk);stp=z['st'][sb];x=None
        if z['md']==0: assert abs(s*(e-stp)-rk)<1e-6
        for k in range(en,en+2000):
            if k==b.last1[sb]: x=A.o[k];x=x-.05 if s>0 else x+.35;break
            g=F['bar'][k]-1
            if k>en and F['bar'][k]!=F['bar'][k-1] and g>sb:
                if ex[g]: x=A.o[k]-.05 if s>0 else A.o[k]+.35;break
                if z['tr'][g]==z['tr'][g]: stp=max(stp,z['tr'][g]) if s>0 else min(stp,z['tr'][g]+.3)
            if s>0 and A.l[k]<=stp: x=(min(A.o[k],stp) if k>en else stp)-.05;break
            if s<0 and A.h[k]+.3>=stp: x=(max(A.o[k]+.3,stp) if k>en else stp)+.05;break
        c+=1;er+=(k!=xt) or abs(s*(x-e)-pnl)>1e-6
print('約定の照合',c,'件 不一致',er)
x=np.concatenate(list(R.values()));d0=pd.DatetimeIndex(A.t[x[:,1].astype(int)]).normalize();d1=pd.DatetimeIndex(A.t[x[:,2].astype(int)]).normalize();print('日またぎ',(d0!=d1).sum(),'/ 指標停止中の新規',b.F['blk'][x[:,0].astype(int)].sum())
