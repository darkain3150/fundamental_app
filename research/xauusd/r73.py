"""73巡目: 目標の持ち高の周りに、売買しない幅を置く。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r64,r65,rb_sig as g
from numba import njit
from r61 import SEG
from r64 import pnl,sh
from r72 import light
A0,A2='2015-04-01','2021-07-01';BD=(0.,.25,.5,.75,1.,1.5)
@njit
def band(w,N,ST,b):
    """外へ出た時だけ幅の端まで直す。休場・停止の間は動かさない"""
    o=np.zeros(len(w));p=0.
    for i in range(len(w)):
        if N[i]>0 and not ST[i]:
            h=b/N[i]
            if p<w[i]-h: p=w[i]-h
            elif p>w[i]+h: p=w[i]+h
        o[i]=p
    return o
if __name__=='__main__':
    dff,A,t1,t2=r65.picks();sd=lambda w:pnl(A,w,dff,A0,A2,.0053,True).std();u=r65.clock('old',t1);v=sum(A['S'][k] for k in t2);c=(1/sd(u),1/sd(v));Z=np.load(g.R+'r72.npz');W={};D={}
    for wh in('old','22','now'):
        d=A if wh=='old' else r64.sigs(wh);W[wh]=[c[0]*(u if wh=='old' else r65.clock(wh,t1))+c[1]*sum(d['S'][k] for k in t2),sum(d['S'].values())/90,Z[wh]];D[wh]={k:x for k,x in d.items() if k!='S'}
        if wh=='old': A=D['old']
    f=lambda wh,w,a,b,c=200.,s=False:round(sh(pnl(D[wh],w,dff,a,b,c,s)),2)
    for i,nm in enumerate(('①65巡目の組','②流れ90通りの平均','③72巡目の並び')):
        o=W['old'][i];q=D['old'];j=(q['ms']>=pd.Timestamp('2018-04-01' if i==2 else A0).value//10**6)&(q['ms']<pd.Timestamp(A2).value//10**6)&(q['N']>0);m=float(np.abs(o[j]*q['N'][j]).mean());R=[]
        for b in BD:
            w={wh:band(W[wh][i].astype(float),D[wh]['N'],D[wh]['st'],b*m) for wh in D};x=w['now'];seg={k:f('now',x,'2023-04-01' if k in('最後','全') and i<2 else a,e) for k,a,e in SEG};y=D['now']['N']>0
            R.append((f('old',w['old'],'2018-04-01' if i==2 else A0,A2,.0053,True),seg,f('22',w['22'],'2021-10-01','2023-01-01')));t=lambda wh:np.abs(np.diff(w[wh])).sum()/max(np.abs(np.diff(W[wh][i])).sum(),1e-12);print(nm,'幅',b,'以前',R[-1][0],seg,'費用0',f('now',x,'2023-04-01','2026-12-01',0.),'21-22',R[-1][2],'残った売買',round(t('now'),2),flush=True)
        k=max(range(6),key=lambda k:R[k][0]);_,seg,v=R[k];print('  選んだ幅',BD[k],'★' if k and seg['全']>R[0][1]['全'] and seg['全']>=2 and sum(seg[z]>0 for z in seg if z!='全')>=4 and v>0 else '通過なし')
    print('終了')
