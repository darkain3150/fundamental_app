"""Account run with trades: all logics are candidates, chosen per state with the judged month hidden, full cost per trade, joint limits and target lock."""
import sys,copy;from port11 import *;from port7 import abc
def cut(b,g):
    c=copy.copy(b)
    for a in('q','p','d','e','J','R','stop','pips'):setattr(c,a,np.asarray(getattr(b,a))[g])
    return c
full=np.full(ND,-1);full[np.flatnonzero(DM)]=np.arange(DM.sum())
def run(B,P,s,pk,rk,tg):
    U={}
    for m in range(1,10):
        i=np.flatnonzero(MOD==m);tr=np.ones(len(P),bool);tr[max(0,i[0]-9):i[-1]+10]=False
        for q in np.unique(s):
            x=P[tr&(s==q)]
            for j in np.argsort(-x.mean(0)/(x.std(0)+1e-9))[:pk]:U.setdefault(int(j),[]).append((m,q))
    Z=[]
    for j,w in U.items():
        b=B[j];day=full[di[b.q]];st_=np.where(day>=0,s[np.maximum(day,0)],-1);g=np.zeros(len(b.q),bool)
        for m,q in w:g|=(lv.mon[b.q]==m)&(st_==q)
        if g.any():Z.append(cut(b,g))
    r=abc(Z,[rk]*len(Z),[.0105]*len(Z),target=tg,show_=False);ms,wd_,lo,wf,ws,mo,nt,tk_,_p=r
    qq=np.concatenate([b.q for b in Z]);k=np.concatenate([b.pips for b in Z])[np.argsort(qq,kind='stable')][tk_>0]
    return dict(mean=ms[:,-1].mean()*100,hit=int((ms[:,-1]>=.0399).sum()),day=wd_*100,low=lo*100,fl=wf*100,risk=mo*100,win=(k>0).mean()*100,W=k[k>0].mean(),L=k[k<=0].mean(),n=nt.sum()/9,ms=(ms[:,-1]*100).round(1).tolist())
if __name__=='__main__':
    t=sys.argv[1]
    if t=='real':import r1,r6,r7;A=bigpool()+r1.B+r6.B0+r6.B+r7.B
    else:A=coins(210,int(t[1:]))
    A=[b for b in A if len(b.q)>40];P=lev(pd.read_pickle(f'{S}/cube_{t}.pkl')[1],2);assert P.shape[1]==len(A)
    enforce_portfolio(len(A),215 if t=='real' else 210,NM,True);SS=st();SS['no switching']=np.zeros(len(MOD),int);o={(n,pk,rk):run(A,P,s,pk,rk,.043) for n,s in SS.items() for pk in(6,12) for rk in(.0035,.007)};pd.to_pickle(o,f'{S}/p12_{t}.pkl')
