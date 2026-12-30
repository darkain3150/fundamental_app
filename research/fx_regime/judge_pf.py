"""Does fitting logic and numbers to each pair help AFTER the choosing period? choose 2024+25, judge 2026. Same procedure on shifted signals = luck."""
import numpy as np,pandas as pd,sys;sys.path.insert(0,'../fx_strength');from panel import PAIRS;S='/tmp/claude-0/s/676557179081/scratchpad';DR=(S+'/y24',S+'/y25',S)
def ld(s):
    W,n=[],[]
    for d in DR:
        a=[pd.read_pickle(f'{d}/pf{m}_{s}.pkl') for m in(60,240)];w=np.concatenate([x['W'] for x in a],1);W.append(w);n.append(np.concatenate([x['n'] for x in a],1))
    return W,n,a[0]
tt=lambda s,q:s/np.sqrt(q+1e-9)
CL=np.array([0 if 'JPY' in p else 1 if p in('AUDNZD','AUDCAD','NZDCAD','AUDUSD','NZDUSD','USDCAD') else 2 if p in('EURUSD','GBPUSD','USDCHF','EURGBP','EURCHF','GBPCHF') else 3 for p in PAIRS])
def judge(s):
    W,n,a=ld(s);live=np.flatnonzero(n[0].sum((1,2,3))>0);W=[w[live] for w in W];n=[x[live].reshape(len(live),-1) for x in n];cl=CL[live];P=len(live);S1=[w.sum(-1).reshape(P,-1) for w in W];Q1=[(w**2).sum(-1).reshape(P,-1) for w in W];nc=24;nl=S1[0].shape[1]//nc
    m=[a_/np.maximum(b_,1) for a_,b_ in zip(S1,n)];good=(n[0]>=8)&(n[1]>=8)&(n[2]>=4);o={}
    dv=[]
    for x,b_,s_ in zip(m,n,S1):pool=s_.sum(0)/np.maximum(b_.sum(0),1);z=(x-pool)*np.sqrt(np.maximum(b_,1));dv.append(np.where(good,z,np.nan))
    c=lambda x,y:(lambda k:np.corrcoef(x[k],y[k])[0,1])(np.isfinite(x)&np.isfinite(y));o['pair quirk 24~25']=c(dv[0],dv[1]);o['pair quirk 25~26']=c(dv[1],dv[2]);o['pair quirk 24~26']=c(dv[0],dv[2])
    q=[np.nanmean(np.where(good,x,np.nan).reshape(P,nl,nc),1) for x in m];q=[x-x.mean(0)-x.mean(1,keepdims=True)+x.mean() for x in q];o['pair numbers 24~25']=np.corrcoef(q[0].ravel(),q[1].ravel())[0,1];o['pair numbers 25~26']=np.corrcoef(q[1].ravel(),q[2].ravel())[0,1]
    s2,q2=S1[0]+S1[1],Q1[0]+Q1[1];t=np.where(good,tt(s2,q2),-9);ws=np.concatenate(W[:2],-1);pw=ws.sum(0).reshape(-1,ws.shape[-1]);tp=tt(pw.sum(1),(pw**2).sum(1));gt=np.zeros_like(t)
    for g in range(4):
        k=np.flatnonzero(cl==g)
        if len(k):gw=ws[k].sum(0).reshape(-1,ws.shape[-1]);gt[k]=tt(gw.sum(1),(gw**2).sum(1))
    r=np.arange(P);T3=t.reshape(P,nl,nc);TL=np.where(T3>-9,T3,np.nan);logic=np.nan_to_num(np.nanmean(TL,2),nan=-9);cn=np.nanargmax(tp.reshape(nl,nc).mean(0));lb=np.argmax(tp.reshape(nl,nc).mean(1))
    pk={'same logic, same numbers for all pairs':np.full(P,np.argmax(tp)),'own logic and own numbers per pair':t.argmax(1),'same logic, own numbers per pair':lb*nc+T3[:,lb].argmax(1),'own logic, same numbers':T3[:,:,cn].argmax(1)*nc+cn,'own logic (steady over all numbers), own numbers':(lambda l:l*nc+T3[r,l].argmax(1))(logic.argmax(1)),'pair and pool evidence blended':(t+tp).argmax(1),'by family of pairs':np.where(good,gt,-9).argmax(1),'own logic, only pairs with t>2.5':np.where(t.max(1)>2.5,t.argmax(1),-1)}
    w3=W[2].reshape(P,-1,W[2].shape[-1])
    for k,i in pk.items():
        u=i>=0;x=w3[r[u],i[u]].sum(0) if u.any() else np.zeros(2);N_=n[2][r[u],i[u]].sum();o[k]=(s2[r[u],i[u]].sum()/max(1,(n[0]+n[1])[r[u],i[u]].sum()),x.sum()/max(N_,1),tt(x.sum(),(x**2).sum()),(S1[2][r[u],i[u]]>0).mean()*100,N_/9)
    return o,pk,live,t,a
if __name__=='__main__':
    R0=judge(0);C=[judge(s)[0] for s in(5,9,13,17,21,25,29,33)];o=R0[0];print('pairs',len(R0[2]),'cells per pair',R0[3].shape[1])
    for k,v in o.items():
        if np.isscalar(v):print(f'{k:22s} real {v:+.3f} | shifted mean {np.mean([c[k] for c in C]):+.3f} max {max(c[k] for c in C):+.3f}')
        else:print(f"{k:50s} chosen yrs {v[0]:+.3f} -> 2026 {v[1]:+.3f} t {v[2]:+.1f} pairs up {v[3]:.0f}% n/mo {v[4]:.0f} | shifted 2026 mean {np.mean([c[k][1] for c in C]):+.3f} t mean {np.mean([c[k][2] for c in C]):+.1f} best {max(c[k][2] for c in C):+.1f}")
    pd.to_pickle(R0[1:],S+'/pf_choice.pkl')
