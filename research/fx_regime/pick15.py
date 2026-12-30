"""Stage 3: from ALL candidates take 15 logics (different idea each, at most 3 of a family, 2 of a permission). Judged with the month hidden from every choice, and on shifted-market controls."""
import sys,os;TAG=os.environ.get('TAG','');import numpy as np,pandas as pd
from base import S
def load(sh):
    X=np.concatenate([np.load(f'{S}/cand_{TAG}{sh}_{i}.npy') for i in range(4)]);I=sum([pd.read_pickle(f'{S}/cand_{TAG}{sh}_{i}.pkl') for i in range(4)],[]);return X.astype(np.float32),I
def rules(X,mon,keep):
    "ways of ranking single logics; all use only `keep` months"
    d=np.isin(mon,keep);Y=X[:,d];sd=Y.std(1)+1e-9;M_=np.stack([X[:,mon==k].sum(1) for k in keep],1)/sd[:,None];t=Y.mean(1)/sd*d.sum()**.5
    return {'t':t,'worst month':M_.min(1)+.1*t,'t, steady':t-.5*M_.std(1)},sd
def choose(X,I,mon,keep,how,k=15,comp=True):
    sc,sd=rules(X,mon,keep);s=sc[how];d=np.isin(mon,keep);top=np.argsort(-s)[:4000];sel=[];ui=set();fam={};gt={};S0=np.zeros(d.sum());Y=X[top][:,d]/sd[top,None]
    alive=np.ones(len(top),bool)
    for _ in range(k):
        if comp and sel:c=(Y@(S0-S0.mean()))/(d.sum()*(S0.std()+1e-9));v=s[top]-3*np.clip(c,0,1)*1.
        else:v=s[top].copy()
        v[~alive]=-99
        while True:
            j=int(v.argmax());n,f,sg,ex,u,_=I[top[j]]
            if v[j]<=-99:return sel,sd
            if n in ui or fam.get(f,0)>=(6 if f=='B' else 3) or (u and gt.get(u,0)>=2):v[j]=-99;alive[j]=False;continue
            break
        sel.append(int(top[j]));ui.add(n);fam[f]=fam.get(f,0)+1;gt[u]=gt.get(u,0)+1;S0+=Y[j];alive[j]=False
    return sel,sd
def main(sh):
    X,I=load(sh);mon=pd.read_pickle(S+'/mon.pkl');out={}
    for how in('t','worst month','t, steady'):
        sel,sd=choose(X,I,mon,range(1,10),how);r=(X[sel]/sd[sel,None]).sum(0);r/=r.std();ins=np.array([r[mon==k].sum() for k in range(1,10)]);h=np.zeros(9);hs=[];ones=[]
        z=np.zeros(len(mon))
        for m in range(1,10):
            keep=[k for k in range(1,10) if k!=m];s2,sd2=choose(X,I,mon,keep,how);w=(X[s2]/sd2[s2,None]);q=w.sum(0)/w[:,mon!=m].sum(0).std();z[mon==m]=q[mon==m];h[m-1]=q[mon==m].sum();ones.append((X[s2][:,mon==m].sum(1)>0).mean())
        out[how]=dict(ins=ins.round(1).tolist(),inS=r.mean()*252**.5,hid=h.round(1).tolist(),hidS=z.mean()/z.std()*252**.5,pos=float(np.mean(ones)),sel=[I[i] for i in sel] if sh==0 else None)
        o=out[how];print(f"shift {sh} of {len(I)} {how:12s} seen Sharpe {o['inS']:.1f} {o['ins']} | hidden Sharpe {o['hidS']:+.2f} {o['hid']} logics positive in hidden month {o['pos']:.0%}",flush=True)
    pd.to_pickle(out,f'{S}/pk_{sh}.pkl');return out
if __name__=='__main__':
    for a in sys.argv[1:]:main(int(a))
