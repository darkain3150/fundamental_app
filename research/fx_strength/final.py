"""usage: python final.py OUT_DIR size | final | causal | synth | cost"""
import sys,numpy as np,pandas as pd,data,strat
from freeze import SETS
O,w=sys.argv[1:3];pd.set_option('display.width',220)
def rep(M,G,nm,a,c,k=.03,tag='',**x):
    sg,cf,kw=SETS[nm](G);kw={**kw,**x};m,l=strat.run(M,sg,cf,a,c,k=k,**kw);q,_=strat.run(M,sg,cf,a,c,k=k,reset=False,**kw);s=strat.tstat(M,l);n=c-a
    return dict(set=nm[:32],k=k,per=tag,mean=m.ret.mean(),t=m.ret.mean()/max(m.ret.std(),1e-9)*n**.5,pos=f'{(m.ret>0).sum()}/{n}',hit4=(m.ret>=.04).sum(),worst=m.ret.min(),worst_day=min(m.wd.min(),q.wd.min()),min_eq=min(m.min_eq.min(),q.min_eq.min()),risk=max(m.risk.max(),q.risk.max()),maxpos=m.maxpos.max(),pips=s['pips'],per_month=s['tr']/n,win=s['win'],R=s['R'],cont_mean=q.ret.mean(),withdrawn=np.maximum(q.end-1,0).sum()),m,l
if w=='size':
    M=data.Mkt(O+'/panel.npz',end='2026-01-01');G=strat.Sig(M);print(pd.DataFrame([rep(M,G,nm,1,24,k,'24-25')[0] for nm in list(SETS)[1:] if 'T-short' not in nm for k in (.03,.06,.1,.15)]).round(4).to_string())
if w=='final':
    M=data.Mkt(O+'/panel.npz');G=strat.Sig(M);r=[]
    for nm in SETS:
        k=.03 if nm!='P1+P2' else .06
        for tag,a,c in (('2024',1,12),('2025',12,24),('2026/1-9',24,33),('all',1,33)):
            d,m,l=rep(M,G,nm,a,c,k,tag);r.append(d)
            if nm=='P1+P2' and tag=='all':
                sv=m.set_index('m').ret.round(3).to_dict();L=l
    print(pd.DataFrame(r).round(4).to_string());print(sv)
    p=(L[:,2]%28).astype(int);y=M.t[L[:,0].astype(int)].year;d=pd.DataFrame(dict(pair=[M.P[i] for i in p],y=y,book=(L[:,2]//28).astype(int),D=L[:,3],pips=L[:,4]/M.pip[p],R=L[:,4]/L[:,6]));print(d.groupby(['book','y']).agg(n=('R','size'),pips=('pips','mean'),R=('R','mean'),win=('pips',lambda x:(x>0).mean())).round(3).to_string())
if w=='causal':
    a=data.Mkt(O+'/panel.npz');ga=strat.Sig(a);b=data.Mkt(O+'/panel.npz',end='2026-04-15 10:20');gb=strat.Sig(b);n=len(b.HT)-1;bad=0
    for nm in SETS:
        for x,y in zip(SETS[nm](ga)[0],SETS[nm](gb)[0]):bad+=not np.array_equal(x[0][:n],y[0][:n]) or not np.allclose(x[1][:n],y[1][:n])
    print('causality mismatches',bad,'ATR',not np.allclose(a.AT[:n],b.AT[:n],equal_nan=True),'day-line check: JST 09:00 changes at server hours',sorted(set(a.t[1:][np.diff(a.day)!=0].hour)))
if w=='synth':
    M=data.Mkt(O+'/panel.npz');G=strat.Sig(M);al=np.ones_like(M.real);print(pd.DataFrame([rep(M,G,nm,a,c,.03 if nm!='P1+P2' else .06,'28 pairs '+t,live=al)[0] for nm in ('T-mid (20d, MA H4, pyramid, partial)','P1+P2') for t,a,c in (('2024',1,12),('2025',12,24))]).round(4).to_string())
