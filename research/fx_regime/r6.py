"""Round 6 books. L: ideas behind the user's list (each reduced to its reason). O: own concepts from other causes."""
from r4 import *
import r4;B0=r4.B;B=[];r4.B=B
b5=Bars(5);b15=Bars(15);b1=Bars(60);A5=AT5
def bars(b,s,c_=.12,gap=0):
    i,p=np.nonzero(np.nan_to_num(s[:-1]));q=b.e[i]+1;g=(q<N-5);g&=~lv.bad[np.minimum(q,N-1)]&(costA[p]<c_);z=(q[g],p[g],s[i,p][g].astype(int));return once(*z,gap) if gap else z
wk_o=M.o[W0][WI];mo0=np.array([np.flatnonzero(lv.mon==m)[0] for m in range(1,NMO+1)]);mo_o=M.o[mo0][lv.mon-1];d_o=M.o[D0][di]
al=np.sign(M.c-mo_o)+np.sign(M.c-wk_o)+np.sign(M.c-d_o);s=np.where((np.abs(al)==3)&(np.abs(np.roll(al,1,0))!=3),np.sign(al),0);B.append(Book('L open prices of month/week/day agree',*bars(b5,s,gap=272),stop=.7,trail=1.2,act=.5,mx=816))
dz=(M.c-wk_o)/A5;s=np.where((np.sign(M.c-mo_o)==np.sign(M.c-wk_o))&(np.abs(M.c-d_o)<.02*A5)&(np.abs(np.roll(M.c,24,0)-d_o)>.25*A5),np.sign(M.c-mo_o),0);B.append(Book('L return to the day open inside month+week side',*bars(b5,s,gap=272),stop=.4,tp=.8,mx=272))
rg=b15.h-b15.l;body=np.abs(b15.c-b15.o);e20=ema(b15.c,20);liq=((b15.LM>=480)&(b15.LM<1000))[:,None];s=np.where((body>.75*rg)&(rg>.7*b15.atr)&(b15.v>sh(b15.v))&liq&(np.sign(b15.c-b15.o)==np.sign(b15.c-e20))&(sh(np.sign(b15.c-b15.o))==-np.sign(b15.c-b15.o)),np.sign(b15.c-b15.o),0);i,p=np.nonzero(s[:-1]);g=(costA[p]<.06)&(b15.e[i]<N-5);i,p=i[g],p[g];d=s[i,p].astype(int);st=np.clip(np.where(d>0,b15.c[i,p]-b15.l[i,p],b15.h[i,p]-b15.c[i,p])/AT5[b15.e[i],p],.06,1);B.append(Book('L strong bar in liquid hours, 1R',b15.e[i]+1,p,d,stop=st,tp=st,mx=48))
for rev,nm in((0,'break'),(1,'reverse')):
    r=[];g_=0
    for c_ in at_clock(600).tolist()+at_clock(900).tolist():
        for p in np.flatnonzero(costA<.06):
            H=M.h[c_-12:c_,p].max();W=M.l[c_-12:c_,p].min();g_+=1;a=AT5[c_,p]
            for d in(1,-1):
                x=(H if d>0 else W) if not rev else (W-.1*a if d>0 else H+.1*a);r.append((c_,p,d,x,c_+12,x-d*.2*a,x+d*.2*a,g_))
    r=list(zip(*r));order(f'L short range bracket 60 min: {nm}',*r[:4],0 if rev else 1,r[4],r[5],r[6],oco=r[7],mx=48)
# double stop: soft one only when the move against is fast -> two books sharing the hard stop, soft handled by struct rule on losers: here approximated by early structural exit
qd2=at_clock(125);qd2=qd2[qd2>5500];z=pick(-ret8(qd2,5440),qd2)
B.append(Book('L stretch unwinds, scaled entry leg 1',*z,stop=1.4,trail=1.6,act=.4,mx=1360))
for f_,nm in((.35,'2'),(.7,'3')):
    x=M.o[z[0],z[1]]-z[2]*f_*AT5[z[0],z[1]];order(f'L stretch unwinds, scaled entry leg {nm}',*z,x,0,z[0]+400,stopx=M.o[z[0],z[1]]-z[2]*1.4*AT5[z[0],z[1]],trail=1.6,act=.4,mx=1360)
# own concepts
v=pd.DataFrame(np.abs(np.diff(np.log(M.c),axis=0,prepend=np.log(M.c[:1]))));jump=(v.rolling(3).sum().to_numpy()>7*np.nan_to_num(v.rolling(272).mean().to_numpy())*3**.5);dr=np.sign(M.c-np.roll(M.c,3,0));ag=np.zeros((N,8))
for x in range(8):ag[:,x]=np.where(B1==x,dr*jump,np.where(B2==x,-dr*jump,0)).sum(1)
w=np.where(np.abs(ag)>=5,np.sign(ag),0);s=np.where(jump&((w[:,B1]*dr>0)|(w[:,B2]*dr<0)),dr,0);x=bars(b5,s,gap=136);B.append(Book('O news-like jump, ride after 1h pause',np.minimum(x[0]+12,N-5),x[1],x[2],stop=.5,trail=.7,act=.3,mx=408));s=np.where(jump&(w[:,B1]==0)&(w[:,B2]==0),-dr,0);x=bars(b5,s,gap=136);B.append(Book('O private jump snaps back',*x,stop=.35,tp=.25,mx=72))
q=at_clock(960);r=np.stack([ret8(q,h) for h in(12,48,136)]);B.append(Book('O same currency leads in 1h, 4h and 11h at NY open',*pick(np.where((np.sign(r)==np.sign(r[0])).all(0),r.mean(0),0),q),stop=.6,clock=22*60))
c6=np.array([np.corrcoef(np.nan_to_num(np.diff(lc[max(0,a-1360):a:12],axis=0)).T)[0] if a>400 else np.zeros(8) for a in at_clock(125)]);q=at_clock(125);r=ret8(q,272);exp_=c6*r[:,[0]];B.append(Book('O move not explained by the dollar reverts',*pick(-(r-exp_)*(np.arange(8)>0),q),stop=.9,trail=1.4,mx=816));B.append(Book('O move explained by the dollar continues',*pick(np.nan_to_num(exp_),q),stop=.9,trail=1.4,mx=816))
hi5=pd.DataFrame(M.h).rolling(1360).max().to_numpy();lo5=pd.DataFrame(M.l).rolling(1360).min().to_numpy()
r=[]
for c_ in at_clock(125):
    if c_<1400:continue
    for p in CH:
        a=AT5[c_,p]
        for d in(1,-1):
            x=lo5[c_-1,p] if d>0 else hi5[c_-1,p]
            if abs(M.o[c_,p]-x)<1.2*a and d*(M.o[c_,p]-x)>.2*a:r.append((c_,p,d,x,c_+260,x-d*.45*a,x+d*.7*a))
r=list(zip(*r));order('O resting orders at the 5-day extreme',*r[:4],0,r[4],r[5],r[6],mx=544)
q=at_clock(1290);atr_=np.array([(M.h[D0[di[a]]:a].max(0)-M.l[D0[di[a]]:a].min(0))/AT5[a] for a in q]);cl=np.array([(M.o[a]-M.l[D0[di[a]]:a].min(0))/(M.h[D0[di[a]]:a].max(0)-M.l[D0[di[a]]:a].min(0)+1e-9) for a in q])
for nm,m_,sg in(('O wide day closing at its end goes on',(atr_>1.2)&(np.abs(cl-.5)>.35),1),('O narrow day: buy the side of 5-day drift',(atr_<.6),0)):
    i,p=np.nonzero(m_&(costA<.12));d=np.sign(cl[i,p]-.5) if sg else np.sign(M.o[q[i],p]-M.o[np.maximum(q[i]-1360,0),p]);B.append(Book(nm,q[i],p,d.astype(int),stop=.7,trail=1.2,act=.5,mx=544))
q=at_clock(125);volr=pd.DataFrame(VOL).rolling(272).sum().to_numpy()[q-1]/np.maximum(pd.DataFrame(VOL).rolling(2720,min_periods=272).mean().to_numpy()[q-1]*272,1);cv_=np.array([volr[:,(B1==x)|(B2==x)].mean(1) for x in range(8)]).T;cv_=cv_-cv_.mean(1,keepdims=True);r=ret8(q,272);B.append(Book('O unusual attention, follow its direction',*pick(np.sign(r)*np.clip(cv_,0,None),q),stop=.9,trail=1.4,mx=816));B.append(Book('O ignored currency drifts on',*pick(np.nan_to_num(ret8(q,1360))*(cv_<0),q),stop=.9,trail=1.4,mx=816))
if __name__=='__main__':print(table(B).round(2).to_string(index=False))
