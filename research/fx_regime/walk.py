"""All slow views together (117 new + 41 old), chosen only on the past: every January the weights come from years before. 10 ways of combining. Control: the same views with scores shifted by years, through the same procedure."""
import glob,numpy as np,pandas as pd;S='/tmp/claude-0/s/676557179081/scratchpad'
sh=lambda x:x.mean()/(x.std()+1e-12)*252**.5
def prep(f):X=pd.read_pickle(f);X.columns=['|'.join(c) for c in X.columns];return X.loc[:,X.std()>0]
def walk(X):
    fr=np.array([c.split('|')[0] for c in X]);yr=X.index.year;O={}
    for y in range(2007,2027):
        tr,te=X[(yr<y)&(yr>=2000)],X[yr==y];s=tr.std();U=tr/s;V=te/s;n=len(tr)/252;sr=U.mean()*252**.5;t=sr*n**.5;r3=U[-756:].mean()*252**.5;r1=U[-252:].mean()*252**.5;C=U.corr().to_numpy();C=.3*C+.7*np.eye(len(C));fw=1/pd.Series(fr).map(pd.Series(fr).value_counts()).to_numpy();k=np.argsort(-sr.to_numpy())
        Fm=U.T.groupby(fr).mean().T;Fs=Fm.mean()/Fm.std()*252**.5;halves=np.minimum(U[:len(U)//2].mean(),U[len(U)//2:].mean())
        W={'all equal':np.ones(len(t)),'every frame equal':fw,'positive in the past':(sr>0)*1.,'best 10':np.isin(np.arange(len(t)),k[:10])*1.,'best 1':np.isin(np.arange(len(t)),k[:1])*1.,'weight by past strength':sr.clip(0),'both signs by strength':sr,'strength and correlation':np.linalg.solve(C,sr),'last 3 years winners':r3.clip(0),'last year winners':r1.clip(0),'good in both halves':halves.clip(0),'frames that worked':fw*(pd.Series(fr).map(Fs).to_numpy()).clip(0)}
        for w,v in W.items():
            q=V.to_numpy()@np.asarray(v,float);z=(U.to_numpy()@np.asarray(v,float)).std()+1e-12;O.setdefault(w,[]).append(pd.Series(q/z,te.index))
    return pd.DataFrame({w:pd.concat(v) for w,v in O.items()})
if __name__=='__main__':
    X=prep(S+'/slow_0.pkl');Y=pd.read_pickle(S+'/lf27.pkl');Y.columns=['old '+str(c)+'|'+str(c) for c in Y];A=walk(X.join(Y));A.to_pickle(S+'/walk.pkl');N_=[walk(prep(f)) for f in glob.glob(S+'/slow_[1-9]*.pkl')]
    ps=(('2007','2015'),('2016','2023'),('2024','2026'),('2007','2026'));m=lambda d,k,v:(lambda q:((q>=k).mean()*100))((v/v.std()*.6).resample('ME').sum())
    print(X.shape[1]+Y.shape[1],'views; chosen on the past only, controls',len(N_));print(pd.DataFrame([[w]+[round(sh(A[w][a:b]),2) for a,b in ps]+[round(np.mean([sh(n[w]) for n in N_]),2) if N_ else np.nan,round(max([sh(n[w]) for n in N_]),2) if N_ else np.nan,round(m(0,2.,A[w]))] for w in A],columns=['way','07-15','16-23','24-26','all','control mean','control best','% months>=2 at 0.6%/day']).to_string(index=False))
