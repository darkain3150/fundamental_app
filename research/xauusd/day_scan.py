"""検査2: 720通りの執行。使い方: day_scan.py T1 → $XAU_WORK/ds_T1.pkl"""
import sys
from fund import *
A=Data('2025-12-31 23:59');q=triggers(A);H=dirs(A.D,A);dr,ms=intraday(H,A,q.ei.values);T=sys.argv[1];k=(q['T']==T).values;q=q[k];dr=dr[k];O=[]
for c in list(dr)+['無方向','常時買い','常時売り']:
    v=dr[c].values if c in dr else {'常時買い':1,'常時売り':-1}.get(c,0)
    for fl in(1,-1):
        if c not in dr and fl<0: continue
        z=q if c=='無方向' else q[q.d.values==fl*v]
        for tp in(4,6,8,10):
            for r in(.5,1,2):
                b=A.bt(z.ei.values,z.d.values,tp*r,tp=tp,xi=z.xi.values);yr=pd.DatetimeIndex(b.t).year;o=dict(T=T,dir=c,flip=fl,tp=tp,sl=r)
                for n,m in(('de',yr<2025),('23',yr==2023),('24',yr==2024),('25',yr==2025)): x,t,nn=dstat(b[m]);o|={n:x,'t'+n:t,'n'+n:nn,'p'+n:b.pnl[m].mean()*10}
                w=b.pnl>0;o|=dict(win=w.mean(),pw=b.pnl[w].mean()*10,pl=b.pnl[~w].mean()*10,hr=((b.x-b.ei)/60).mean());O.append(o)
O=pd.DataFrame(O);O.to_pickle(S+f'ds_{T}.pkl');print(T,'シグナル',len(q),'ドル円欠損',ms,'行',len(O))
