from acct import *
import LF
from constitution import H as HY
c=LF.ctxF();Zo=np.load(S+'/old.npz');bh=Bars(60);assert len(bh.e)==len(Zo['ht'])
def fromsig(s,**k):
    i,p=np.nonzero(s[:-1]);q=bh.e[i]+1;g=(q<N-3);g&=~lv.bad[np.minimum(q,N-1)];return q[g],p[g],s[i,p][g].astype(int)
def vs(n):return np.asarray(HY['fundamental'][n]['f'](c),float)*np.ones((c.nD,8))
def at(s,m):
    "daily view -> traded at minute m of the same server day (known since 02:00)"
    q=np.array([D0[g]+np.searchsorted(SM[D0[g]:D1[g]],m) for g in c.g]);return s,np.minimum(q,N-4)
def vb(name,s,k=3,m=125,thr=0.,**kw):s,q=at(s,m);return Book(name,*pick(s,q,k=k,thr=thr),**kw)
def pool():
    B=[];Xs=c.X;r20=I(c,-df(Xs,20)/(sd(c.r,60)*20**.5))
    B.append(Book('old unwind',*fromsig(Zo['u']),stop=.75,trail=1.5,mx=1380));B.append(Book('old failed thrust',*fromsig(Zo['f']),stop=.5,clock=22*60))
    B.append(vb('20d stretch',r20,stop=1.5,mx=1360));B.append(vb('20d stretch tight+trail',r20,stop=.6,trail=1.5,act=0,mx=1360));B.append(vb('drawdown recovers',vs('drawdown recovers'),stop=1.,trail=2.,mx=2176));B.append(vb('one factor rules fade',vs('fade when one factor rules'),stop=1.,trail=2.,mx=1360));B.append(vb('calm carry',vs('calm-day drift as yield'),stop=1.,mx=2176));B.append(vb('foreign hours fade',vs('foreign-hours return fades'),stop=1.,mx=2176));B.append(vb('narrow shock',vs('narrow shock reverts'),stop=1.,mx=2176))
    return B
I=LF.I
if __name__=='__main__':
    B=pool();print(table(B,False).round(2).to_string(index=False));print(pd.DataFrame(np.corrcoef([b.P for b in B])).round(2).to_string())
    for b in B:
        for tg in(0.,.043):show(f'{b.name} .7% tg{tg}',merge([b],[.007]),target=tg)
    for w in((.007,.005),(.0105,.007)):
        for tg in(0.,.043):show(f'old two {w} tg{tg}',merge(B[:2],w),target=tg)
