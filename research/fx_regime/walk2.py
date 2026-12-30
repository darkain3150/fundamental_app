"""Correct version of walk.py: views are combined as POSITIONS, opposite wishes cancel, costs are charged once on what is really held and traded. Past-only choice each January on gross results. Control: scores of every view shifted by the same number of days against prices."""
import sys;from slow import *;from multiprocessing import Pool
AL={('new '+a,n):s for (a,n),s in VW.items()}|{('old '+f,n):s for f,d in H.items() for n,s in d.items()};nm=list(AL)
def one(a):
    k,h=a;s=AL[nm[k]].replace([np.inf,-np.inf],nan)
    if h:s=pd.DataFrame(np.roll(s.to_numpy(),h,0),ix,C8)
    w=book(z0(s.fillna(0)),10);return w.to_numpy(np.float32),pnl(w)[1].to_numpy()
def go(h):
    o=[one((k,h)) for k in range(len(nm))];W=np.stack([x[0] for x in o]);Gx=np.nan_to_num(np.stack([x[1] for x in o],1));fr=np.array([a for a,_ in nm]);y_=np.asarray(ix.year);fw=1/pd.Series(fr).map(pd.Series(fr).value_counts()).to_numpy();R_={}
    for y in range(2007,2027):
        t0=np.flatnonzero((y_<y)&(y_>=2000))[:-2];te=np.flatnonzero(y_==y);U=Gx[t0];s=U.std(0)+1e-9;U=U/s;sr=U.mean(0)*15.87;n=len(U)/252;C=.3*np.nan_to_num(np.corrcoef(U.T))+.7*np.eye(len(s));k=np.argsort(-sr);a_=np.abs(sr);ka=np.argsort(-a_);r3=U[-756:].mean(0)*15.87
        fm={f:(lambda x:x.mean()/x.std()*15.87)(U[:,fr==f].mean(1)+1e-12*np.arange(len(U))) for f in set(fr)};fs=np.array([fm[f] for f in fr]);hv=np.minimum(U[:len(U)//2].mean(0),U[len(U)//2:].mean(0));shr=lambda x:np.sign(x)*np.clip(np.abs(x)*n**.5-1.5,0,None)
        for w,v in {'all equal':np.ones(len(s)),'every frame equal':fw,'positive in the past':(sr>0)*1.,'best 10':np.isin(np.arange(len(s)),k[:10])*1.,'best 1':np.isin(np.arange(len(s)),k[:1])*1.,'both signs by strength':sr,'both signs, only strong ones':shr(sr),'strength and correlation':np.linalg.solve(C,sr),'last 3 years, both signs':r3,'good in both halves':hv.clip(0),'frames that worked, both signs':fw*fs}.items():
            v=np.asarray(v)/s;X_=np.einsum('k,ktc->tc',v,W[:,te]);sd_=(Gx[t0]@v).std()+1e-12;R_.setdefault(w,[]).append(pd.DataFrame(X_/sd_*.006,ix[te],C8))
    out={}
    for w,l_ in R_.items():
        x=pd.concat(l_).reindex(ix).fillna(0);p,g=pnl(x);out[w]=p['2007':];out[w+'|gross']=g['2007':]
    return h,pd.DataFrame(out)
if __name__=='__main__':
    hs=[0]+[int(x) for x in sys.argv[1:]]
    with Pool(4) as pl:
        for h,d in pl.imap_unordered(go,hs):d.to_pickle(f'/tmp/claude-0/s/676557179081/scratchpad/walk2_{h}.pkl');print(h,flush=True)
