"""EXECUTION layer: how much of a decision is lost before it is a position. Yardsticks: implementation shortfall against the mid at the decision (unfilled orders are charged the move they missed),
fill rate, adverse selection. Whether the direction was right is NOT judged here. Paths are mid prices in pips, turned so that + = the wanted direction."""
from sets import *
from constitution import hyp
W,T=60,240
class C_:pass
def ctx(k,n=5000):
    z=np.load(S+'/fx/m1_c.npz');c=C_();q,p,d=decisions(k,n,60);c.q,c.p,c.d=q,p,d;J=q[:,None]*5+np.arange(-W,T+31);P=p[:,None];pip=np.where(np.median(M.c,0)>20,.01,.0001);c.sp=(M.sp/pip)[p];c.sl=.2
    ref=z['o'][q*5,p];f=lambda x:((x[J,P]-ref[:,None])/pip[P]*d[:,None]);O,H,L_,C=[f(z[x]) for x in 'ohlc'];c.O,c.C=O,C;c.H=np.where(d[:,None]>0,H,L_);c.L=np.where(d[:,None]>0,L_,H)
    v=z['v'];c.V=v[J,P];c.vn=np.median(c.V[:,:W],1)[:,None]+1;c.r=np.diff(c.C,axis=1,prepend=c.C[:,:1]);c.s1=c.r[:,1:W].std(1)+.05;c.s5=(c.C[:,5:W]-c.C[:,:W-5]).std(1)+.05;c.atr=(AT5[q,p]/pip[p])
    tt=pd.DatetimeIndex(z['t']);c.min=np.asarray(tt.minute)[J];c.price=z['o'][J,P];c.pip=pip[p];lc=cur(np.log(z['c']));sg=d[:,None];c.B=(lc[J,B1[p][:,None]]-lc[q*5,B1[p]][:,None])*sg*1e4;c.Q=-(lc[J,B2[p][:,None]]-lc[q*5,B2[p]][:,None])*sg*1e4;return c
R=lambda c:np.arange(len(c.q));cl=lambda t:np.clip(t,0,T)
def mk(c,t=0):t=np.broadcast_to(t,len(c.q));return np.where(t>=0,cl(t),-1),np.where(t>=0,c.O[R(c),W+cl(t)]+c.sp/2+c.sl,np.nan)
def firstt(mask,t0,t1):
    "first minute in [t0,t1) with mask, else -1"
    m=mask[:,W:W+T]&(np.arange(T)>=np.reshape(t0,(-1,1)))&(np.arange(T)<np.reshape(t1,(-1,1)));return np.where(m.any(1),m.argmax(1),-1)
def lim(c,x,t0=0,t1=60,trough=.2):
    "resting order x pips better than the mid at decision; needs a trade through"
    x=np.broadcast_to(x,len(c.q)).astype(float);t=firstt(c.L+c.sp[:,None]/2<=-x[:,None]-trough,t0,t1);return t,np.where(t>=0,-x,np.nan)
def stp(c,x,t0=0,t1=60):
    x=np.broadcast_to(x,len(c.q)).astype(float);t=firstt(c.H+c.sp[:,None]/2>=x[:,None],t0,t1);return t,np.where(t>=0,np.maximum(x,c.O[R(c),W+cl(t)]+c.sp/2)+c.sl,np.nan)
def els(c,a,t):b=mk(c,t);u=a[0]<0;return np.where(u,b[0],a[0]),np.where(u,b[1],a[1])
def when(c,mask,t0,t1,force=True):
    "market one minute after the first close satisfying mask; at the deadline if force"
    t=firstt(mask,t0,t1);t=np.where(t>=0,t+1,np.broadcast_to(t1,len(c.q)) if force else -1);return mk(c,t)
def nofill(c,a,k):return np.where(k,-1,a[0]),np.where(k,np.nan,a[1])
def A(f,n,w,s='own'):return lambda g:hyp('execution',f,n,w,s)(g)
E=lambda g:[(1.,g)]
ru=lambda x,n:pd.DataFrame(x.T).rolling(n,min_periods=1).mean().to_numpy().T
F='patience against immediacy';A(F,'market now','certainty is worth the spread')(lambda c:E(mk(c)));A(F,'rest at own side of the spread','the other side may come to us','audit')(lambda c:E(lim(c,c.sp/2)));A(F,'rest one 5-min sigma better','noise is larger than the spread','audit')(lambda c:E(lim(c,c.s5)));A(F,'rest two sigma better 4h','only a deep dip is a bargain')(lambda c:E(lim(c,2*c.s5,0,T)));A(F,'rest then cross at 15 min','patience with a limit on regret','audit')(lambda c:E(els(c,lim(c,c.sp/2,0,15),15)))
F='ask the market for proof';A(F,'stop above signal bar 0.05 day range','buy only if others also buy','audit')(lambda c:E(stp(c,.05*c.atr,0,120)));A(F,'break of the last hour high','a new extreme shows real demand')(lambda c:E(stp(c,c.H[:,:W].max(1)+c.sp/2,0,120)));A(F,'one 5-min close onward','filters a single spike','audit')(lambda c:E(when(c,c.C>0,4,60)));A(F,'three rising minutes','small buyers have arrived')(lambda c:E(when(c,(c.r>0)&(np.roll(c.r,1,1)>0)&(np.roll(c.r,2,1)>0),0,60)));A(F,'proof with a price cap','proof is useless if it costs too much','audit')(lambda c:(lambda a:E(nofill(c,a,a[1]>.05*c.atr+c.sp)))(stp(c,.05*c.atr,0,120)))
F='minute-scale rhythm';A(F,'first opposite minute','impulses breathe within minutes','audit')(lambda c:E(when(c,c.r<0,0,15)));A(F,'dip then turn','sellers tried and failed','audit')(lambda c:E(when(c,(c.r>0)&(np.roll(c.r,1,1)<0)&(c.C<0),1,30)));A(F,'below 20-min average','buy under the local mean')(lambda c:E(when(c,c.C<ru(c.C,20)-c.s1[:,None],0,30)));A(F,'two sigma flush','a flush empties sellers')(lambda c:E(when(c,c.r<-2*c.s1[:,None],0,60)));A(F,'lowest of last 15 minutes holds 3','selling has dried up')(lambda c:E(when(c,(lambda m:(m>=np.roll(m,3,1)))(pd.DataFrame(c.L.T).rolling(15).min().to_numpy().T)&(c.C<=0),3,45)))
F='average out the noise';sl_=lambda c,ts,w=None:[((w or [1/len(ts)]*len(ts))[i],mk(c,t)) for i,t in enumerate(ts)];A(F,'three clips over 15 min','one print is noisy','audit')(lambda c:sl_(c,(0,7,15)));A(F,'six clips over an hour','longer averaging')(lambda c:sl_(c,range(0,60,10)));A(F,'half now half resting','certainty and price together','audit')(lambda c:[(.5,mk(c)),(.5,els(c,lim(c,c.s5,0,60),60))]);A(F,'ladder of three depths','unknown depth of the dip','audit')(lambda c:[(1/3,mk(c)),(1/3,lim(c,c.s5,0,T)),(1/3,lim(c,2*c.s5,0,T))]);A(F,'front loaded clips','information decays quickly')(lambda c:sl_(c,(0,5,15),[.5,.3,.2]))
F='clock of liquidity';A(F,'step off the round minute','schedules fire at full and half hours','audit')(lambda c:E(mk(c,3)));A(F,'wait 10 minutes','the crowd acting on the same bar is done')(lambda c:E(mk(c,10)));A(F,'wait for the next half hour','new flow arrives on schedule')(lambda c:E(mk(c,30)));A(F,'minute 50-55 of the hour','quiet before the hour')(lambda c:E(when(c,(c.min>=50)&(c.min<55),0,60)));A(F,'busy minute only','tight spreads need activity','audit')(lambda c:E(when(c,c.V>1.5*c.vn,0,30)))
F='avoid the informed counterparty';spd=lambda c:c.C-np.roll(c.C,3,1);A(F,'pull limit if price rushes at it','fast approaches carry news','audit')(lambda c:(lambda a:E(nofill(c,a,(a[0]>=0)&(spd(c)[R(c),W+cl(a[0])-1]<-3*c.s1*3**.5))))(lim(c,c.s5)));A(F,'pull limit on heavy volume','someone knows more')(lambda c:(lambda a:E(nofill(c,a,(a[0]>=0)&(c.V[R(c),W+cl(a[0])-1]>3*c.vn[:,0]))))(lim(c,c.s5)));A(F,'only slow drift fills','bored sellers are good counterparties')(lambda c:(lambda a:E(nofill(c,a,(a[0]>=0)&(a[0]<5))))(lim(c,c.s5)));A(F,'limit that needs a reclaim','fill after the seller is beaten')(lambda c:(lambda t:E(mk(c,np.where(t>=0,(lambda u:np.where(u>=0,u+1,-1))(firstt(c.C>-.5*c.s5[:,None],np.maximum(t,0),T-1)),-1))))(firstt(c.L<-c.s5[:,None],0,60)));A(F,'skip if a spike just happened','the spike maker is on the other side')(lambda c:E(when(c,ru(np.abs(c.r),5)<1.5*c.s1[:,None],0,60)))
F='where other orders rest';A(F,'at last hour low','stops of early buyers rest there')(lambda c:E(lim(c,np.maximum(-c.L[:,:W].min(1),c.sp/2),0,120)));A(F,'at middle of the last hour','fair price of the hour')(lambda c:E(lim(c,np.maximum(-(c.H[:,:W].max(1)+c.L[:,:W].min(1))/2,c.sp/2),0,120)))
def rnd(c):x=c.price[:,W]/c.pip;return np.where(c.d>0,x%50,(-x)%50)
A(F,'just in front of the 50-pip figure','clusters of limit orders')(lambda c:E(lim(c,np.maximum(rnd(c)-1,c.sp/2),0,120)));A(F,'at volume weighted hour price','institutions benchmark to it','audit')(lambda c:E(lim(c,np.maximum(-(c.C[:,:W]*c.V[:,:W]).sum(1)/(c.V[:,:W].sum(1)+1),c.sp/2),0,120)));A(F,'below last hour low','collect the stop run')(lambda c:E(lim(c,-c.L[:,:W].min(1)+c.s5,0,T)))
F='control of regret';A(F,'cancel if target side goes first','a train that left is gone','audit')(lambda c:(lambda a,u:E(nofill(c,a,(u>=0)&(u<a[0]))))(lim(c,c.s5,0,T),firstt(c.H>3*c.s5[:,None],0,T)));A(F,'chase when 1 sigma away','missing it costs more than paying')(lambda c:(lambda a,u:E(els(c,nofill(c,a,(u>=0)&(u<=a[0])),np.where(u>=0,u+1,60))))(lim(c,c.s5,0,60),firstt(c.H>c.s5[:,None],0,60)));A(F,'chase only if near','avoid buying the extension','audit')(lambda c:(lambda a:E(els(c,a,np.where(c.C[:,W+29]<.1*c.atr,30,-1))))(lim(c,c.sp/2,0,30)));A(F,'follow the mean with the limit','re-price instead of waiting','audit')(lambda c:E((lambda x:(lambda t:(t,np.where(t>=0,x[R(c),W+cl(t)],np.nan)))(firstt(c.L+c.sp[:,None]/2<=x-.2,0,60)))(np.roll(ru(c.C,10),1,1)-c.sp[:,None]/2)));A(F,'random deadline 1-30','do not be predictable')(lambda c:E(mk(c,np.random.default_rng(1).integers(1,31,len(c.q)))))
F='state of volatility';rv=lambda c,n:ru(np.abs(c.r),n);A(F,'enter after cooling','spreads and slips shrink','audit')(lambda c:E(when(c,rv(c,5)<.6*rv(c,60),0,60)));A(F,'enter as it wakes up','movement starts after waking')(lambda c:E(when(c,rv(c,5)>1.4*rv(c,60),0,60)));A(F,'depth scaled by awake volatility','wild markets give deeper dips')(lambda c:E(lim(c,c.s5*np.where(rv(c,10)[:,W-1]>rv(c,60)[:,W-1],1.5,.5))));A(F,'market when wild, rest when calm','drift risk against spread')(lambda c:(lambda a,b,k:E((np.where(k,a[0],b[0]),np.where(k,a[1],b[1]))))(mk(c),els(c,lim(c,c.sp/2,0,30),30),rv(c,10)[:,W-1]>rv(c,60)[:,W-1]))
F='which leg is moving';A(F,'wait until both currencies agree','a one-legged move is half a story')(lambda c:E(when(c,(c.B-np.roll(c.B,10,1)>0)&(c.Q-np.roll(c.Q,10,1)>0),0,60)));A(F,'wait until both legs dipped','joint dip is noise of the whole market')(lambda c:E(when(c,(c.B<0)&(c.Q<0),0,60)));A(F,'enter when only quote leg dips','base story still intact')(lambda c:E(when(c,(c.B>0)&(c.Q<0),0,60)));A(F,'pair lags its currencies','the pair catches up with the basket')(lambda c:E(when(c,(c.B+c.Q)*c.price*1e-4/c.pip[:,None]-c.C>c.s1[:,None],0,60)))
def ev(c,legs):
    e=c.C[:,W+T-1];sh_=np.zeros(len(c.q));f=np.zeros(len(c.q));ad=np.zeros(len(c.q));tm=np.zeros(len(c.q))
    for w,(t,x) in legs:
        k=t>=0;sh_+=w*np.where(k,np.nan_to_num(x),e+c.sp/2+c.sl);f+=w*k;ad+=w*np.where(k,c.C[R(c),np.minimum(W+cl(t)+30,W+T+29)]-c.O[R(c),W+cl(t)],0);tm+=w*np.where(k,t,0)
    return sh_/c.sp,f,ad/c.sp,tm
def work(k):
    from constitution import H
    c=ctx(k);wk=np.unique(lv.wkid[c.q],return_inverse=True)[1];b=ev(c,E(mk(c)))[0];out=[]
    for n,h in H['execution'].items():
        s,f,a,t=ev(c,h['f'](c));x=b-s;g=lambda v:np.bincount(wk,v).sum()/np.sqrt((np.bincount(wk,v)**2).sum()+1e-12);hf=lv.mon[c.q]<=5;out.append((k,h['frame'],n,s.mean(),x.mean(),g(x) if x.std()>0 else 0,x[hf].mean(),x[~hf].mean(),f.mean(),(a.sum()/max(f.sum(),1)),t.sum()/max(f.sum(),1),s.std()/b.std() if b.std()>0 else np.nan))
    pd.DataFrame(out,columns='set frame name shortfall saved t h1 h2 fill adverse wait risk'.split()).to_pickle(f'{S}/LX_{k}.pkl');print(k,len(c.q),'done',flush=True)
