"""Round 1: thirty-odd unrelated concepts, one natural setting each."""
from bk import *
import LF
B=[];add_=lambda *a,**k:B.append(Book(*a,**k))
def filt(e,k):return tuple(x[k] for x in e)
q21=at_clock(21*60);q10=at_clock(10*60);q2=at_clock(125)
add_('late NY push is given back',*pick(-ret8(q21,48),q21),mx=816,stop=1.);add_('late NY push given back, structure exit',*pick(-ret8(q21,24),q21),mx=816,stop=1.,struct=48,act=.3)
add_('morning move of Asia+early London runs to the close',*pick(ret8(q10,96),q10),stop=.6,clock=21*60);add_('same, held 5 days',*pick(ret8(q10,96),q10),stop=1.2,mx=1360)
add_('20 day stretch unwinds',*pick(-ret8(q2[21:],5440),q2[21:]),stop=1.5,mx=1360)
z=pick(-ret8(q21,48),q21);r20=ret8(z[0],5440)[np.arange(len(z[0])),B1[z[1]]]-ret8(z[0],5440)[np.arange(len(z[0])),B2[z[1]]];add_('late NY push given back when also 20d stretched',*filt(z,np.sign(r20)==-z[2]),stop=1.)
qf=at_clock(21*60,(4,));add_('friday push reversed over the weekend',*pick(-ret8(qf,136),qf),stop=1.,mx=272);qm=at_clock(125,(0,));add_('monday follows friday close push',*pick(ret8(qm,60),qm),stop=.7,mx=220)
# night quiet: stretched against a 4h mean while volatility is low
def night(k=2.2,tp=.15,stop=.5,a=22*60,b=6*60):
    c=M.c;m_=pd.DataFrame(c).rolling(36).mean().to_numpy();s=pd.DataFrame(c).rolling(36).std().to_numpy();g=np.where((SM>=a)|(SM<b),1,0)[:,None]*(np.abs(c-m_)>k*s);i,p=np.nonzero(g[:-1]);d=-np.sign(c[i,p]-m_[i,p]).astype(int);k_=cheap(p,.06);return once(i[k_]+1,p[k_],d[k_],24)
add_('quiet hours elastic band',*night(),stop=.5,tp=.12,mx=72);add_('daytime elastic band (control)',*night(a=9*60,b=0),stop=.5,tp=.12,mx=72)
# failed push: the exit layer's discovery turned into an entry
def fpush(up=.4,win=136,lw=48):
    H=pd.DataFrame(M.h).rolling(win).max().to_numpy();W=pd.DataFrame(M.l).rolling(win).min().to_numpy();lo=pd.DataFrame(M.l).rolling(lw).min().shift().to_numpy();hi=pd.DataFrame(M.h).rolling(lw).max().shift().to_numpy();c=M.c;ah=pd.DataFrame(M.h).rolling(win).apply(np.argmax,raw=True).to_numpy();al=pd.DataFrame(M.l).rolling(win).apply(np.argmin,raw=True).to_numpy();o=np.roll(c,win,0);A=AT5
    s=np.where((H-o>up*A)&(c<lo)&(ah>win/3)&(c>o),-1,np.where((o-W>up*A)&(c>hi)&(al>win/3)&(c<o),1,0));s[:win+48]=0;i,p=np.nonzero(s[:-1]);k=~lv.bad[i+1]&cheap(p);return once(i[k]+1,p[k],s[i,p][k],136)
x=fpush();add_('failed push loses its 4h floor',*x,stop=.6,mx=272);add_('failed push, trail',*x,stop=.6,mx=816,trail=.6,act=.4)
def dip(k=.8,win=272):
    o=np.roll(M.c,win,0);g=np.abs(M.c-o)>k*AT5;s=np.where(g,-np.sign(M.c-o),0);t=np.sign(M.c-M.o);t3=(t+np.roll(t,1,0)+np.roll(t,2,0));s=np.where(np.sign(t3)==s,s,0);s[:win]=0;i,p=np.nonzero(s[:-1]);kk=~lv.bad[i+1]&cheap(p);return once(i[kk]+1,p[kk],s[i,p][kk].astype(int),272)
x=dip();add_('one-day overextension bounces',*x,stop=1.2,tp=.4,mx=816)
# fundamental views as calendars of bets
c=LF.ctxF();from constitution import H as HY
def view(n,h=5,k=3,every=1,**kw):
    s=np.asarray(HY['fundamental'][n]['f'](c),float)*np.ones((c.nD,8));ix=np.arange(c.nD);return pick(s[ix],c.q[ix],k=k)
for n,h in(('narrow shock reverts',8),('foreign-hours return fades',8),('calm-day drift as yield',8),('streak of 4 days reverts',3),('fade when one factor rules',5),('drawdown recovers',8),('risk trend 3d',4),('yesterday predicts by network',4),('laggard joins its bloc',5),('home-hours return informs',8),('weekend gap continues',3),('small steady news',8),('broad shock drifts next day',2)):add_('view: '+n,*view(n),stop=1.5,mx=272*h)
# single moments with own exits
al=lambda n,tf,sgn=1,cst=.12:(lambda e:filt((e[0],e[1],e[2]*sgn),cheap(e[1],cst)))(ev(n,tf))
add_('volume climax',*al('volume climax reversal','b'),stop=.5,tp=.4,mx=136);add_('effort without result',*once(*al('effort no result','a')),stop=.5,mx=136);add_('previous close repels',*once(*al('prev close magnet','b',-1)),stop=.4,mx=136);add_('awesome twin peaks',*once(*al('awesome twin peaks','b')),stop=.6,mx=272)
add_('usd leads commodity, faded',*once(*al('usd leads commodity crosses','b',-1)),stop=.5,mx=136);add_('donchian month trend trail',*once(*al('break of last swing','c')),stop=1.5,trail=2.,mx=5440)
hh_,ll_=[lv.hl((TM>=540)&(TM<900))[i] for i in(0,1)];A0=AT5[D0]
sc=lv.scan(M.h,M.l,M.c,A0,hh_,ll_,lv.first((LM>=480)&(SM>=300)),lv.first((LM>=660)&(SM>=300)),np.zeros((40000,6)))
for ty,nm in((0,'London breaks Tokyo box'),(1,'London false break of Tokyo box')):
    e=sc[sc[:,3]==ty];Q,P,D=e[:,0].astype(int),e[:,1].astype(int),e[:,2].astype(int);k=cheap(P);add_(nm,Q[k],P[k],D[k],stop=.5,clock=21*60);r=ret8(Q,96)[np.arange(len(Q)),B1[P]]-ret8(Q,96)[np.arange(len(Q)),B2[P]];s=ret8(Q,96);one=(np.sign(s[np.arange(len(Q)),B1[P]])==D)&(np.sign(s[np.arange(len(Q)),B2[P]])==-D);add_(nm+' both currencies agree',Q[k&one],P[k&one],D[k&one],stop=.5,clock=21*60)
qx=lv.first(LM>=965);qx=qx[(qx<D1)&(ddow<5)];add_('after London fix, reverse last 3h',*pick(-ret8(qx,36),qx),stop=.5,mx=136);qn=lv.first(NM>=480);qn=qn[(qn<D1)&(ddow<5)];add_('New York takes over London trend',*pick(ret8(qn,72),qn),stop=.5,clock=22*60);add_('New York reverses London trend',*pick(-ret8(qn,72),qn),stop=.5,clock=22*60)
if __name__=='__main__':
    t=table(B);print(t.round(2).to_string(index=False));C_=np.corrcoef([b.P for b in B]);print('mean pair correlation',C_[np.triu_indices(len(B),1)].mean().round(3))
