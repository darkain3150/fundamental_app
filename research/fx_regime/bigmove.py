"""What comes before a BIG move of this pair (size only, no side), and which hours drift."""
from judge_s import *;f2=[a+x for x in(' HIGH',' LOW') for a in nf];G=[]
for r in R:
    v=np.abs(r['fw'][:,:,1]);thr=np.nanquantile(v,.9,0);big=np.where(np.isfinite(v),v>thr,np.nan);G.append(np.array([[np.nanmean(big[r['T'][p][:,f],p])/.1 if r['T'][p][:,f].sum()>20 else np.nan for f in range(150)] for p in range(28)]))
c=lambda a,b:(lambda k:np.corrcoef(a[k],b[k])[0,1])(np.isfinite(a)&np.isfinite(b));print('lift persistence 24~25 %.2f 25~26 %.2f'%(c(G[0],G[1]),c(G[1],G[2])));q=[x-np.nanmean(x,0) for x in G];print('pair-specific part %.2f %.2f'%(c(q[0],q[1]),c(q[1],q[2])));mn=np.nanmin(np.stack(G),0);av=np.nanmean(np.stack(G),0);o=np.argsort(-np.nanmean(np.stack([np.nanmean(x,0) for x in G]),0))[:8];print('common',[(f2[i],[round(np.nanmean(x[:,i]),2) for x in G]) for i in o])
for p in range(28):i=np.argsort(-np.nan_to_num(mn[p]))[:3];print(PAIRS[p],[(f2[k],round(float(av[p,k]),1),round(float(mn[p,k]),1)) for k in i])
H=[]
for r in R:
    t=pd.DatetimeIndex(r['t']);h=np.asarray((t-pd.Timedelta(hours=0)).hour);d=r['fw'][:,:,0];d=d-np.nanmean(d,0);H.append(np.array([[np.nanmean(d[h==x,p]) for x in range(24)] for p in range(28)]));N_=np.array([(h==x).sum() for x in range(24)])
print('hour drift (4h) persistence',round(c(H[0],H[1]),2),round(c(H[1],H[2]),2));mi=np.where((np.sign(H[0])==np.sign(H[1]))&(np.sign(H[1])==np.sign(H[2])),np.min(np.abs(np.stack(H)),0),0)*np.sign(H[0]);j=np.argsort(-np.abs(mi).ravel())[:14]
for x in j:p,k=divmod(x,24);print(PAIRS[p],'after server hour',k,'next 4h',[round(float(y[p,k]),3) for y in H],'cost',round(float(cost[p,0,0,0]),3))
