"""Round 7 books. L: ideas behind the added list (system inside a system, daily reversal, pattern/minute/high-low breaks, New York opening range on FX). O: own, other causes."""
from r6 import *
from lib1 import L
import r4;B=[];r4.B=B
Ct,Ht,Lt,Ot=M.c[D1-1],np.maximum.reduceat(M.h,D0),np.minimum.reduceat(M.l,D0),M.o[D0];wd=np.flatnonzero(ddow<5);nx=np.append(wd[1:],-1);Cw,Hw,Lw,Ow=[x[wd] for x in(Ct,Ht,Lt,Ot)];qn_=np.where(nx>=0,D0[nx]+12,N)
def daily(s,c_=.12):i,p=np.nonzero(np.nan_to_num(s));g=(qn_[i]<N-5)&(costA[p]<c_);return qn_[i][g],p[g],s[i,p][g].astype(int)
r20=ret8(np.minimum(qn_,N-1),5440);g20=np.nan_to_num(r20[:,B1]-r20[:,B2]);sd_=np.sign(Cw-Ow);mid=(Hw+Lw)/2
run3=(sd_==sh(sd_))&(sh(sd_)==sh(sd_,2));s=np.where((np.abs(sh(sd_)+sh(sd_,2)+sh(sd_,3))==3)&(sd_==-sh(sd_))&(sd_*(Cw-sh(mid))>0),sd_,0);B.append(Book('L daily run of 3 is reversed by a strong day',*daily(s),stop=.9,trail=1.5,act=.4,mx=1360));s2=np.where((s!=0)&(np.sign(g20)==-s),s,0);B.append(Book('L same, against the 20 day stretch',*daily(s2),stop=.9,trail=1.5,act=.4,mx=1360))
# system inside a system: the slow system (20 day unwind) grants permission, a fast one of the opposite character finds the moment
perm=np.zeros((N,28));
for k,q in enumerate(qn_):
    if q<N:perm[q:(qn_[k+1] if k+1<len(qn_) else N)]=-np.sign(g20[k])*(np.abs(g20[k])>np.quantile(np.abs(g20[k]),.6))
for nm,tf,ch in(('swing liquidity sweep','a','sweep'),('rsi2 connors','b','dip'),('break of last swing','a','break'),('squeeze','b','squeeze')):
    if nm not in REG:continue
    q,p,d=ev(nm,tf);g=(perm[q,p]==d)&(costA[p]<.12);B.append(Book(f'L slow unwind permits, fast {ch} enters',*once(q[g],p[g],d[g],272),stop=.6,trail=1.4,act=.4,mx=1360))
hh20=pd.DataFrame(Hw).rolling(20).max().shift().to_numpy();ll20=pd.DataFrame(Lw).rolling(20).min().shift().to_numpy();s=L(Cw>hh20,Cw<ll20);B.append(Book('L 20 day high-low break',*daily(s),stop=1.,trail=2.,mx=2720));hh5=pd.DataFrame(Hw).rolling(5).max().shift().to_numpy();ll5=pd.DataFrame(Lw).rolling(5).min().shift().to_numpy();s=L((Hw>hh5)&(Cw<hh5),(Lw<ll5)&(Cw>ll5))*-1;B.append(Book('O 5 day extreme touched and refused at the close',*daily(s),stop=.8,trail=1.4,act=.4,mx=816))
ny0=lv.first((NM>=510)&(SM>=600));r=[];rr=[]
for g_ in range(ND):
    a=ny0[g_]
    if ddow[g_]>4 or a>=D1[g_]-80:continue
    m=a+6;H=M.h[a:m].max(0);W=M.l[a:m].min(0)
    for p in np.flatnonzero(costA<.08):
        for d in(1,-1):r.append((m,p,d,H[p] if d>0 else W[p],m+36,W[p] if d>0 else H[p],g_*100+p))
r=list(zip(*r));order('L New York first half hour break',*r[:4],1,r[4],r[5],oco=r[6],clock=22*60)
x1=pd.DataFrame(M.h).rolling(12).max().shift().to_numpy();x2=pd.DataFrame(M.l).rolling(12).min().shift().to_numpy();nar=(x1-x2)<.12*AT5;s=np.where(nar&((SM>=600)&(SM<1080))[:,None],L(M.c>x1,M.c<x2),0);x=bars(b5,s,.06,48);B.append(Book('L tight hour pops, 10-pip style target',*x,stop=.12,tp=.12,mx=24));B.append(Book('L tight hour pops, let it run',*x,stop=.15,trail=.4,act=.3,clock=22*60))
# own
q=at_clock(600);q=q[q>1400];tk_=ret8(q,96);mv=np.abs(tk_).argmax(1);sc=np.zeros((len(q),8));sc[np.arange(len(q)),mv]=np.sign(tk_[np.arange(len(q)),mv])
Q,Pp,D=[],[],[]
for i,a in enumerate(q):
    c_=mv[i];ps=np.flatnonzero(((B1==c_)|(B2==c_))&(costA<.12));sg=sc[i,c_];u=np.array([(M.o[a,p]-M.o[max(a-96,0),p])/AT5[a,p]*(1 if B1[p]==c_ else -1)*sg for p in ps]);k=np.argsort(u)[:2];Q+=[a]*len(k);Pp+=list(ps[k]);D+=[int(sg if B1[ps[j]]==c_ else -sg) for j in k]
B.append(Book('O Tokyo mover: its laggard pairs catch up',Q,Pp,D,stop=.5,clock=22*60))
rk_=np.argsort(np.argsort(np.nan_to_num(ret8(np.minimum(qn_,N-1),1360)),1),1);ch=rk_-np.vstack([np.zeros((3,8)),rk_[:-3]]);ch[:8]=0;k=qn_<N-5;B.append(Book('O biggest climber in the week ranking goes on',*pick(ch[k].astype(float),qn_[k]),stop=.9,trail=1.5,mx=816));B.append(Book('O biggest climber in the week ranking falls back',*pick(-ch[k].astype(float),qn_[k]),stop=.9,trail=1.5,mx=816))
up=np.zeros((N,8));dl=np.nan_to_num(np.diff(lc,axis=0,prepend=lc[:1]))/np.nan_to_num(sg8,nan=1e9);a1=pd.DataFrame(np.clip(dl,0,None)**2).rolling(544).sum().to_numpy();a2=pd.DataFrame(np.clip(dl,None,0)**2).rolling(544).sum().to_numpy();ss=(a1-a2)/(a1+a2+1e-12);q=at_clock(125)[3:]
B.append(Book('O violence is one-sided: follow',*pick(ss[q-1],q),stop=.9,trail=1.5,mx=816));B.append(Book('O violence is one-sided: exhausted',*pick(-ss[q-1],q),stop=.9,trail=1.5,mx=816))
vv=pd.DataFrame(np.sign(dl)*1.).rolling(544).mean().to_numpy();B.append(Book('O many small steps against few large: side with small steps',*pick(np.where(np.sign(vv)!=np.sign(ss),np.nan_to_num(vv),0)[q-1],q),stop=.9,trail=1.5,mx=816))
q=at_clock(1290);z=pick(-ret8(q[21:],5440),q[21:]);x=M.o[z[0],z[1]]-z[2]*.15*AT5[z[0],z[1]];order('O unwind bought only in the quiet night dip',*z,x,0,z[0]+180,stopx=M.o[z[0],z[1]]-z[2]*1.*AT5[z[0],z[1]],trail=1.5,act=.4,mx=1360)
if __name__=='__main__':print(table(B).round(2).to_string(index=False))
