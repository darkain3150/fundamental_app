"""Round 2: what does the account exit do on (a) coin flips, (b) out-of-month learned bets, (c) the 20-day unwind"""
from acct import *
z=np.load(S+'/ml1.npz',allow_pickle=True);q0=z['q0'];PR=pd.read_pickle(S+'/ml1_p.pkl')
def mlbook(P,k,mx,stop,clk=None,**kw):
    Q,Pp,D=[],[],[]
    for i in range(len(q0)):
        if clk and SM[q0[i]] not in clk:continue
        x=P[i]
        if np.isnan(x).any():continue
        o=np.argsort(-np.abs(x)+9*(costA>.12))[:k];Q+= [q0[i]]*k;Pp+=list(o);D+=list(np.sign(x[o]).astype(int))
    return Book('ml',Q,Pp,D,stop=stop,mx=mx,**kw)
rng=np.random.default_rng(3);q=np.repeat(q0,3);coin=[Book('coin',q,np.random.default_rng(s).integers(0,28,len(q)),np.random.default_rng(s+50).choice([-1,1],len(q)),stop=1.,mx=816) for s in range(6)]
print(table([mlbook(PR[h,n],3,h,st) for h,n,st in((272,'ridge 1e4',1.),(272,'gbm',1.),(816,'gbm',1.5),(1360,'gbm',1.5),(1360,'ridge 1e4',1.5))],False).round(2).to_string(index=False))
for r_ in(.003,.007):
    for tg,mo in((0.,0),(.043,0),(.043,1)):
        a=[play(merge([b],[r_]),target=tg,mode=mo,starts=ROLL) for b in coin];a=np.concatenate(a);print('COIN risk',r_,'target',tg,mo,'mean %.2f  >=4 %.0f%%'%(a[:,0].mean()*100,(a[:,0]>=.0399).mean()*100))
q2=at_clock(125);u=Book('20d',*pick(-ret8(q2[21:],5440),q2[21:]),stop=1.5,mx=1360)
for nm,b in(('ml 1d ridge',mlbook(PR[272,'ridge 1e4'],3,272,1.)),('ml 5d gbm',mlbook(PR[1360,'gbm'],3,1360,1.5)),('20d unwind',u)):
    for r_ in(.0035,.007,.0105):
        for tg,mo in((0.,0),(.043,0),(.043,1)):show(f'{nm} risk {r_} target {tg} mode {mo}',merge([b],[r_]),target=tg,mode=mo)
