"""Why did v4/v8 fail on 2019-21?  usage: python why_failed.py DATA_DIR OLD_DATA_DIR acct | regime | ideas"""
import sys,warnings,glob;warnings.filterwarnings('ignore')
import engine as E,v8,losses as Z,pandas as pd,numpy as np
from holdout import V4,V8,CF,tst
R,O,w=sys.argv[1:4];pd.set_option('display.width',240)
if w!='ideas':
    BK={'19-21':v8.make(O,'2022-01-01',start='2019-01-01'),'24-26':v8.make(R)}
if w=='acct':
    for p,b in BK.items():
        n=len(b.ms)
        for nm,S,k in CF:
            q=pd.concat([b.path(S,k=k,i0=i,i1=i+1) for i in range(n)]);full=b.path(S,k=k);g=b.L[(b.log[:,0]>0),0].astype(int);b.path(S,k=k);g=np.sort(b.L[b.log[:,0]>0,0].astype(int));t=b.M.ts.iloc[g];gap=t.diff().dt.days.max()
            print(p,nm,'every month restarted at 10M: mean %.4f t %.2f pos %d/%d hit4 %d worst %.4f min_eq %.4f worst_day %.4f | continuous: trades %d longest gap without entry %s days, last entry %s'%(q.ret.mean(),tst(q.ret),(q.ret>0).sum(),n,(q.ret>=.04).sum(),q.ret.min(),q.min_eq.min(),q.worst_day.min(),len(g),gap,t.iloc[-1].date()))
if w=='regime':
    X=[]
    for p,b in BK.items():
        M=b.M;d=M.D;pc=d.c.shift();f=pd.DataFrame(dict(atr_pct=d.atr/pc*100,atr=d.atr,cost_share=.4/(.3*d.atr),er60=(pc-pc.shift(60)).abs()/pc.diff().abs().rolling(60).sum(),ret60=(pc/pc.shift(60)-1)*100,vexp=d.atr/d.atr.rolling(120,min_periods=40).median()))
        for i,n in enumerate(b.names):
            L=b.L[b.ls==i];k=M.dk[L[:,0].astype(int)];x=f.iloc[k].reset_index(drop=True);x['D']=L[:,2];x['R']=L[:,3]/L[:,4];x['gross']=(L[:,3]+.4)/L[:,4];x['s']=n;x['p']=p;x['y']=M.days[k].year;X.append(x)
    X=pd.concat(X);X['tw']=X.ret60*X.D;Y=X[X.s.isin(list('ACDEHSX'))]
    print(Y.pivot_table(index='s',columns='y',values='R').round(3).to_string());print('GROSS (no cost)');print(Y.pivot_table(index='s',columns='y',values='gross').round(3).to_string())
    print('by year',Y.groupby('y')[['atr_pct','cost_share','er60']].median().round(3).to_string())
    Y=Y[Y.s.isin(list('ACDEH'))]
    for c,bins in (('atr_pct',[0,.8,1.1,1.5,2,9]),('er60',[0,.05,.1,.2,1]),('tw',[-99,-5,0,5,10,99]),('vexp',[0,.8,1,1.25,9]),('cost_share',[0,.03,.05,.08,.12,1])):
        print(Y.assign(q=pd.cut(Y[c],bins)).pivot_table(index='q',columns='p',values='R',aggfunc=['mean','size']).round(3).to_string())
if w=='ideas':
    g=lambda P:pd.concat([pd.read_pickle(f) for f in glob.glob(P+'/idea_0_?.pkl')]);a,b=g(R),g(O)
    for x in (a,b):x['par']=x.par.astype(str)
    m=a.merge(b,on=['fam','par'],suffixes=('_n','_o'));F=m.groupby('fam')[['R_n','t_n','R_o','t_o','R2019','R2020','R2021','R2024','R2025','R2026','win_o','pips_o']].median();F['k']=m.groupby('fam').size()
    print(len(m),'configs; rank corr of R: configs %.2f families %.2f'%(m.R_n.rank().corr(m.R_o.rank()),F.R_n.rank().corr(F.R_o.rank())));print('configs with t>2 in 24-26: %d, of these R>0 in 19-21: %d, t>1: %d'%((m.t_n>2).sum(),((m.t_n>2)&(m.R_o>0)).sum(),((m.t_n>2)&(m.t_o>1)).sum()))
    print('top in 24-26');print(F.sort_values('t_n',ascending=False).head(12).round(2).to_string());print('top in 19-21');print(F.sort_values('t_o',ascending=False).head(12).round(2).to_string())
    y=[f'R{k}' for k in (2019,2020,2021,2024,2025,2026)];m['pos']=(m[y]>0).sum(axis=1);print('configs positive in all 6 years:',(m.pos==6).sum(),' expected if coin flips at the same rate: %.1f'%(len(m)*np.prod([(m[c]>0).mean() for c in y])));print(m[m.pos==6][['fam','par','n_n','R_n','t_n','n_o','R_o','t_o']+y].round(2).to_string())
