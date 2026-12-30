"""FUNDAMENTAL layer: which currency, which way. Daily decision at server 02:00. Score>0 = expected stronger. Sign fixed by the reason BEFORE testing. No stops, no entries, no exits."""
from lib3 import *
from constitution import hyp
class Ctx:pass
def ctxF():
    c=Ctx();X,_=index(M.HT);X=X-X.mean(axis=1).to_numpy()[:,None];c.dates=X.index;c.X=X.to_numpy();c.r=np.nan_to_num(df(c.X));c.n=len(c.X);c.dow_=np.asarray(X.index.dayofweek);c.dom_=np.asarray(X.index.day);c.mon_=np.asarray(X.index.month)
    q=first_bar();c.g=np.flatnonzero((q<N)&(ddow<5));c.q=q[c.g];c.day=pd.DatetimeIndex(lv.ud)[c.g];c.k=np.searchsorted(X.index+pd.Timedelta(days=1,hours=1),M.t[c.q],side='right')-1
    v5=cur(np.log(M.c));c.v5=v5;c.V=cur(np.log(M.o))[c.q];c.nD=len(c.q);c.sig=D_(c.r).rolling(60).std().to_numpy()[c.k]
    r5=np.nan_to_num(df(v5));c.r5=r5;ses=dict(tokyo=(TM>=540)&(TM<1020),london=(LM>=480)&(LM<780),ny=(NM>=480)&(NM<1020));c.S={}
    for s,k in ses.items():c.S[s]=np.array([r5[D0[d]:D1[d]][k[D0[d]:D1[d]]].sum(0) for d in c.g])
    # inferred news: 30-min move, robust z by time of day, breadth among the 7 crosses, relative volume
    m30=v5-np.vstack([np.zeros((6,8)),v5[:-6]]);sl=SM//30;sc=np.zeros_like(m30)
    for s in np.unique(sl):i=np.flatnonzero(sl==s);sc[i]=D_(np.abs(m30[i])).shift(6).rolling(120,min_periods=30).median().to_numpy()*1.48
    z_=np.nan_to_num(m30/(sc+1e-9));p30=np.log(M.c)-np.log(np.vstack([np.repeat(M.c[:1],6,0),M.c[:-6]]));br=np.zeros_like(z_)
    for x in range(8):br[:,x]=np.where(B1==x,np.sign(p30),np.where(B2==x,-np.sign(p30),0)).sum(1)
    vr_=np.zeros_like(z_);sl5=SM//5;rv5=np.zeros(VOL.shape)
    for s in np.unique(sl5):i=np.flatnonzero(sl5==s);rv5[i]=VOL[i]/(D_(VOL[i]).shift().rolling(20,min_periods=8).median().to_numpy()+1)
    for x in range(8):vr_[:,x]=rv5[:,(B1==x)|(B2==x)].mean(1)
    c.rv5=rv5;news=(np.abs(z_)>4)&(np.abs(br)>=6);thin=(np.abs(z_)>4)&(np.abs(br)<=5);dd=lambda f:np.array([f(slice(D0[d],D1[d])) for d in c.g])
    def big(mask):return dd(lambda s:np.where(mask[s].any(0),(m30[s]*mask[s])[np.argmax(np.abs(m30[s]*mask[s]),0),np.arange(8)],0))
    c.news,c.thin=big(news),big(thin);c.newsret=dd(lambda s:(r5[s]*np.where(D_(news[s]*1.).rolling(12,min_periods=1).max().to_numpy()[::-1][::-1]>0,1,0)).sum(0));c.dret=dd(lambda s:r5[s].sum(0));c.vol=dd(lambda s:vr_[s].mean(0));c.vret=dd(lambda s:(r5[s]*vr_[s]).sum(0));c.after=dd(lambda s:np.where(news[s].any(0),v5[s][-1]-v5[s][np.where(news[s].any(0),np.argmax(np.abs(m30[s]*news[s]),0),0),np.arange(8)],0))
    gp=np.zeros((c.nD,8));
    for j,d in enumerate(c.g):
        if ddow[d]==0 and D0[d]>0:gp[j]=v5[D0[d]+12]-v5[D0[d]-1]
    c.gap=gp;pv_=np.log(M.o)[c.q];s20=np.sign(np.nan_to_num(df(pv_,10)));c.breadth=np.array([sum(np.where(B1==x,1,-1)[p]*s20[:,p] for p in range(28) if x in(B1[p],B2[p])) for x in range(8)]).T/7;return c
def first_bar():return first((SM>=125)&(SM<240))
from lv import first
def fh(frame,name,why,src='own'):return hyp('fundamental',frame,name,why,src)
I=lambda c,x:np.asarray(x,float)[c.k]             # index-day score -> decision day
Y=lambda x,n=1:sh(np.asarray(x,float),n)           # 2026 server-day feature known the next day
xs=lambda s:s-np.nanmean(s,1,keepdims=True)
F='slow diffusion of policy views';A=lambda n,w,f,s='own':fh(F,n,w,s)(f)
A('60d momentum','policy gaps are priced slowly',lambda c:I(c,df(c.X,60)),'audit');A('120d momentum','macro trends persist',lambda c:I(c,df(c.X,120)),'audit');A('acceleration 20 vs 60','repricing speeds up before it matures',lambda c:I(c,df(c.X,20)-df(c.X,60)/3),'audit')
A('small steady news','many small moves get under-noticed',lambda c:I(c,df(c.X,60)*np.abs(rs(np.sign(c.r),60))/60),'audit');A('momentum skipping last week','remove short-term reversal from trend',lambda c:I(c,sh(df(c.X,60),5)));A('all horizons agree','belief shared by fast and slow money',lambda c:I(c,sum(np.sign(df(c.X,k)) for k in(5,20,60,120))));A('young trend only','late trends are crowded',lambda c:I(c,(lambda s:np.where(rs((np.sign(s)==np.sign(sh(s,20)))*1.,1)==0,s,0))(c.X-sma(c.X,50))),'audit')
F='overreaction and fair value'
A('5d overshoot reverts','temporary flow pressure relaxes',lambda c:I(c,-df(c.X,5)/(sd(c.r,60)*5**.5)),'audit');A('20d stretch reverts','positions built over a month are closed',lambda c:I(c,-df(c.X,20)));A('1y deviation reverts','purchasing-power pull',lambda c:I(c,-(c.X-sma(c.X,250))),'audit');A('value once momentum turned','cheap and no longer falling',lambda c:I(c,np.where(np.sign(c.X-sma(c.X,250))!=np.sign(df(c.X,20)),-(c.X-sma(c.X,250)),0)),'audit')
A('half-year range edge reverts','extremes lack new buyers',lambda c:I(c,-((c.X-ll(c.X,120))/(hh(c.X,120)-ll(c.X,120))-.5)));A('streak of 4 days reverts','short-term traders take profit',lambda c:I(c,-np.where(np.abs(rs(np.sign(c.r),4))==4,np.sign(c.r),0)));A('economic twins converge','AUD-NZD and EUR-CHF share a cycle',lambda c:I(c,(lambda s:np.column_stack([0*s[:,0],-s[:,1],0*s[:,0],-s[:,0],0*s[:,0],0*s[:,0],s[:,1],s[:,0]]))(z(np.column_stack([c.X[:,3]-c.X[:,7],c.X[:,1]-c.X[:,6]]),60))),'audit')
F='surprise inferred from price'
A('broad shock drifts 3 days','a real surprise is absorbed slowly',lambda c:rs(Y(c.news),3)/c.sig,'audit');A('broad shock drifts next day','late desks follow',lambda c:Y(c.news)/c.sig);A('narrow shock reverts','a jump without breadth is liquidity',lambda c:-rs(Y(c.thin),2)/c.sig,'audit');A('second same-sign shock','confirmation of a policy shift',lambda c:(lambda s:np.where(np.abs(s)>=2,np.sign(s),0))(rs(Y(np.sign(c.news)),12)),'audit');A('failed news','shock fully given back shows opposite positioning',lambda c:Y(np.where((np.sign(c.after)*np.sign(c.news)<0)&(np.abs(c.after)>.8*np.abs(c.news)),np.sign(c.after),0)),'audit')
A('news return minus quiet return','informed vs uninformed part',lambda c:rs(Y(2*c.newsret-c.dret),10)/c.sig,'audit');A('accumulated surprises 20d','data beats matter in sum',lambda c:rs(Y(c.news),20)/c.sig,'audit');A('biggest day of last 10 persists','the largest repricing had a cause',lambda c:I(c,D_(np.where(np.abs(c.r)>=hh(np.abs(c.r),10),c.r,np.nan)).ffill(limit=9).fillna(0).to_numpy()));A('weekend gap continues','news arrived while closed',lambda c:c.gap/c.sig)
F='global risk appetite'
rk=lambda c,n:(lambda f:f[:,None]*np.array([-1,0,0,1,-1,1,-1,1.]))(df(c.X[:,[3,7,5]].mean(1)-c.X[:,[4,6,0]].mean(1),n))
A('risk trend 3d','risk mood drives blocs',lambda c:I(c,rk(c,3)),'audit');A('risk trend 20d','risk cycles last weeks',lambda c:I(c,rk(c,20)));A('risk mood snaps back','one-week mood swings are overdone',lambda c:I(c,-rk(c,5)))
def carry(c):
    v=np.abs(c.r).mean(1);q=D_(v).rolling(120).quantile(.33).to_numpy().ravel();return D_(np.where((v<=q)[:,None],c.r,np.nan)).rolling(250,min_periods=40).mean().to_numpy()
vr_=lambda c:(D_(np.abs(c.r).mean(1)).rolling(5).mean()/D_(np.abs(c.r).mean(1)).rolling(60).mean()).to_numpy().ravel()
A('calm-day drift as yield','inflows on calm days reveal carry demand',lambda c:I(c,np.where(vr_(c)[:,None]<1.1,carry(c),0)),'audit');A('carry unwind','levered holders exit together',lambda c:I(c,np.where(vr_(c)[:,None]>1.3,-carry(c),0)),'audit');A('normalisation after shock','risk taking returns when vol falls',lambda c:I(c,np.where(vr_(c)[:,None]<.7*hh(vr_(c)[:,None],20),carry(c),0)),'audit')
A('haven of the moment','haven role rotates',lambda c:I(c,(lambda risk:np.array([(c.r[max(0,i-120):i+1][np.argsort(risk[max(0,i-120):i+1])[:15]].mean(0))*(1 if risk[max(0,i-2):i+1].sum()<0 else -1) if i>60 else np.zeros(8) for i in range(c.n)]))(np.nan_to_num(rk(c,1)[:,3]))),'audit');A('dollar cycle','US story moves all at once',lambda c:I(c,np.where(np.arange(8)[None,:]==0,1.,-1/7)*np.sign(df(c.X[:,[0]],10))*(np.abs(df(c.X[:,[0]],10))>1.2*sd(c.r[:,[0]],60)*10**.5)),'audit')
F='flows with a calendar'
bdl=lambda c:np.asarray(pd.Series(range(c.nD)).groupby(c.day.month).transform(lambda s:np.arange(len(s))[::-1]));bdf=lambda c:np.asarray(pd.Series(range(c.nD)).groupby(c.day.month).cumcount());mtd=lambda c:np.array([c.V[j]-c.V[max(0,j-bdf(c)[j])] for j in range(c.nD)])
A('month-end rebalancing','hedgers sell winners of the month',lambda c:-mtd(c)/c.sig*(bdl(c)<=2)[:,None],'audit');A('turn of month unwinds it','the pressure is gone',lambda c:np.where((bdf(c)<=1)[:,None],-(c.V-sh(c.V,4))/c.sig,0),'audit');A('gotobi dollar demand','Japanese importers buy dollars on 5/10 days',lambda c:np.where(np.isin(c.day.day,(5,10,15,20,25,30))[:,None],np.array([1,0,0,0,-1.,0,0,0]),0),'audit');A('first two days set the week','fund managers position early',lambda c:np.where((c.day.dayofweek==2)[:,None],(c.V-sh(c.V,2))/c.sig,0),'audit')
A('friday squares the week','risk is cut before the weekend',lambda c:np.where((c.day.dayofweek==4)[:,None],-(c.V-sh(c.V,4))/c.sig,0));A('last week leader rests on monday','no new flow at the open',lambda c:np.where((c.day.dayofweek==0)[:,None],-(c.V-sh(c.V,5))/c.sig,0));A('same weekday memory','institutional schedules repeat',lambda c:(Y(c.dret,5)+Y(c.dret,10)+Y(c.dret,15))/c.sig)
F='who moved it (session attribution)'
hm=lambda c:np.column_stack([c.S['ny'][:,0],c.S['london'][:,1],c.S['london'][:,2],c.S['tokyo'][:,3],c.S['tokyo'][:,4],c.S['ny'][:,5],c.S['london'][:,6],c.S['tokyo'][:,7]])
A('home-hours return informs','locals know first',lambda c:rs(Y(hm(c)),10)/c.sig,'audit');A('foreign-hours return fades','outsiders push without information',lambda c:-rs(Y(c.dret-hm(c)),10)/c.sig);A('ny move continues','US desks carry the macro view',lambda c:rs(Y(c.S['ny']),3)/c.sig);A('london move continues','largest pool of flow',lambda c:rs(Y(c.S['london']),3)/c.sig);A('tokyo move fades','thin hours overshoot',lambda c:-rs(Y(c.S['tokyo']),3)/c.sig);A('sessions disagree: follow later one','new information wins',lambda c:Y(np.where(np.sign(c.S['london'])!=np.sign(c.S['ny']),c.S['ny'],0))/c.sig);A('all sessions agree','demand from every region',lambda c:Y(np.where(np.abs(sum(np.sign(c.S[s]) for s in c.S))==3,np.sign(c.dret),0)))
F='network of currencies'
def ridge(c,lam=30):
    o=np.zeros((c.n,8));z_=np.nan_to_num(c.r/sd(c.r,60))
    for i in range(200,c.n):a=z_[i-200:i];o[i]=z_[i]@np.linalg.solve(a[:-1].T@a[:-1]+lam*np.eye(8),a[:-1].T@a[1:]) if i<c.n else 0
    return o
def resid(c,n):
    o=np.zeros((c.n,8));e=np.zeros((c.n,8))
    for i in range(120,c.n):
        a=c.r[i-120:i];u,s,w=np.linalg.svd(a-a.mean(0),full_matrices=False);e[i]=c.r[i]-c.r[i]@w[:2].T@w[:2]
    return e
A('yesterday predicts by network','slower markets catch up',lambda c:I(c,ridge(c)),'audit');A('own-story momentum','country news lasts longer than common shocks',lambda c:I(c,rs(resid(c,2),60)),'audit');A('own-story overshoot reverts','isolated flow has no follow-up',lambda c:I(c,-rs(resid(c,2),5)));A('breadth of strength','true strength shows in all crosses',lambda c:np.where(np.abs(c.breadth)>.8,c.breadth,0),'audit')
A('laggard joins its bloc','neighbours share shocks',lambda c:I(c,(lambda q:np.array([[q[i,0]*0,q[i,[2,6]].mean()-q[i,1],q[i,[1,6]].mean()-q[i,2],q[i,[7,5]].mean()-q[i,3],q[i,6]-q[i,4],q[i,[3,7]].mean()-q[i,5],q[i,1]-q[i,6],q[i,3]-q[i,7]] for i in range(c.n)]))(np.nan_to_num(df(c.X,5)))));A('leader of variance leads','transmitters of shocks are early',lambda c:I(c,(lambda s:np.where(s==s.max(1,keepdims=True),np.sign(df(c.X,5)),0))(np.nan_to_num(np.abs(rs(resid(c,2),10))/sd(c.r,60)))),'audit')
F='participation (tick volume)'
A('move on heavy volume persists','many participants agree',lambda c:(lambda a:np.where(a>1.15,1,0)*Y(c.dret))(Y(c.vol))/c.sig);A('move on thin volume reverts','nobody confirmed the price',lambda c:-(lambda a:np.where(a<.95,1,0)*Y(c.dret))(Y(c.vol))/c.sig);A('volume-weighted minus plain return','informed trades come in busy minutes',lambda c:rs(Y(c.vret-c.dret*c.vol),5)/c.sig);A('rising attention with drift','attention brings followers',lambda c:np.sign(Y(rs(c.dret,5)))*np.nan_to_num(Y(sma(c.vol,3)/sma(c.vol,15)-1)));A('attention peak ends the move','last buyers arrive on peak volume',lambda c:np.where(Y(c.vol)>=Y(hh(c.vol,15)),-np.sign(Y(rs(c.dret,5))),0))
F='crowding and asymmetry'
A('negative skew currency is overheld','crash-prone longs demand a premium later',lambda c:I(c,D_(c.r).rolling(60).skew().to_numpy()),'audit');A('smooth winner is crowded','calm trends attract leverage, then break',lambda c:I(c,-df(c.X,20)/(rs(np.abs(c.r),20)+1e-9)));A('lottery day fades','attention to one big day is excessive',lambda c:I(c,-np.where(hh(c.r,20)>-ll(c.r,20),hh(c.r,20),ll(c.r,20))));A('low volatility currency wins','risk is underpaid in volatile ones',lambda c:I(c,-sd(c.r,60)));A('drawdown recovers','forced sellers are done after a slide',lambda c:I(c,(hh(c.X,60)-c.X)-(c.X-ll(c.X,60))));A('extreme one-way run stops','official or profit-taking resistance',lambda c:I(c,np.where(np.abs(df(c.X,10))>2.5*sd(c.r,60)*10**.5,-np.sign(df(c.X,10)),0)),'audit')
F='regime decides follow or fade'
disp=lambda c:np.nanstd(df(c.X,20),1);med=lambda x,n=120:D_(x).rolling(n,min_periods=60).median().to_numpy().ravel()
m20=lambda c:df(c.X,20)
A('follow when currencies differ','selection only pays with dispersion',lambda c:I(c,m20(c)*(disp(c)>med(disp(c)))[:,None]),'audit');A('fade when currencies are alike','noise dominates small gaps',lambda c:I(c,-m20(c)*(disp(c)<med(disp(c)))[:,None]));A('own variance ratio picks side','trending currencies trend, others revert',lambda c:I(c,m20(c)*(rs(df(c.X,5)**2,120)/(5*rs(c.r**2,120)+1e-12)-1)),'audit');A('fade in high falling vol','the shock is over',lambda c:I(c,-m20(c)*((vr_(c)>1)&(np.nan_to_num(df(vr_(c)[:,None],3)).ravel()<0))[:,None]),'audit');A('follow in rising vol','new information keeps coming',lambda c:I(c,df(c.X,5)*((vr_(c)>1)&(np.nan_to_num(df(vr_(c)[:,None],3)).ravel()>0))[:,None]))
A('fade when one factor rules','a single bet unwinds together',lambda c:I(c,-m20(c)*(lambda p:(p>med(p))[:,None])(np.array([np.linalg.svd(np.nan_to_num(c.r[max(0,i-40):i+1]),compute_uv=False)[0]**2/((c.r[max(0,i-40):i+1]**2).sum()+1e-15) for i in range(c.n)]))),'audit');A('reset after a break','old trend is void after a structural jump',lambda c:I(c,D_(np.where(np.abs(c.r)>2.5*sh(sd(c.r,60)),np.sign(c.r),np.nan)).ffill(limit=15).fillna(0).to_numpy()),'audit')
def ord_(x):return np.argsort(np.argsort(x,1),1).astype(float)
def ic(a,b):
    a,b=ord_(a),ord_(b);a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True);return (a*b).sum(1)/42.
def run():
    """Yardsticks: rank_ic (order of 8 currencies vs the order that follows), view_half_life (days over which NEW correct information keeps arriving), move_size_ic (does a stronger view mean a bigger move)."""
    from constitution import H
    c=ctxF();HZ=(1,2,3,5,10);half=np.asarray(c.day<'2026-05-16');out=[];rng=np.random.default_rng(0);nn=c.nD
    fw=lambda a,b:np.vstack([(c.V[b:]-c.V[:len(c.V)-(b-a)][a:] if a else c.V[b:]-c.V[:-b]),np.full((b,8),np.nan)])/c.sig
    CU={h:fw(0,h) for h in HZ};MA={k:fw(k-1,k) for k in range(1,11)};jit=rng.random((nn,8))*1e-9
    def ev(s,f,abs_=False,cols=None):
        s=np.where(np.isfinite(s),s,np.nan);ok=(np.nanstd(s,1)>1e-15)&~np.isnan(f).any(1)&~np.isnan(s).any(1);x=np.full(nn,np.nan)
        if ok.sum()<8:return x
        a=xs(s)[ok];b=f[ok]
        if abs_:a,b=np.abs(a),np.abs(b)
        x[ok]=ic(a+jit[ok]*np.abs(a).max(1,keepdims=True),b);return x
    def nw(x,h):
        n=(~np.isnan(x)).sum()
        if n<8:return np.nan,0.,n
        m_=np.nanmean(x);e=np.where(np.isnan(x),0,x-m_);v=(e*e).sum()
        for l in range(1,h):v+=2*(1-l/h)*(e[l:]*e[:-l]).sum()
        return m_,m_*n/np.sqrt(max(v,.3*(e*e).sum())),n
    S_={n:np.asarray(v['f'](c),float)*np.ones((nn,8)) for n,v in H['fundamental'].items()}
    for n,s in S_.items():
        mg=np.cumsum([nw(ev(s,MA[k]),1)[0] for k in range(1,11)]);life=int(np.nanargmax(mg))+1 if np.nanmax(mg)>0 else 0
        for h in HZ:
            x=ev(s,CU[h]);m_,t,k=nw(x,h);z_=ev(s,CU[h],True);sj=s.copy();sj[:,4]=np.nanmedian(s,1);fj=CU[h].copy();fj[:,4]=np.nanmedian(np.delete(CU[h],4,1),1);out.append((H['fundamental'][n]['frame'],n,h,k,m_,t,np.nanmean(x[half]),np.nanmean(x[~half]),np.nanmean(ev(sj,fj)),nw(z_,h)[0],nw(z_,h)[1],life))
    r=pd.DataFrame(out,columns='frame name h days ic t ic1 ic2 noJPY size_ic size_t life'.split());P=[];Q=[]
    for d in rng.integers(20,nn-20,40):
        b=[nw(ev(np.roll(s,int(d),0),CU[h]),h)[1] for s in S_.values() for h in(1,3,10)];P.append(np.nanmax(b));Q.append(np.mean(np.array(b)>1.5))
    r.to_pickle(S+'/LF.pkl');pd.set_option('display.width',220);q=r[r.h.isin((1,3,10))]
    print('FUNDAMENTAL views',len(S_),'days',nn,'| best t real %.2f placebo median %.2f 90%% %.2f | share t>1.5 real %.3f placebo %.3f'%(q.t.max(),np.median(P),np.quantile(P,.9),(q.t>1.5).mean(),np.mean(Q)))
    print(r.groupby(['frame','h']).ic.mean().unstack().round(3).to_string());print(r[r.days>=40].sort_values('t',ascending=False).drop_duplicates('name').head(20).round(2).to_string(index=False));print('few days');print(r[r.days<40].sort_values('t',ascending=False).drop_duplicates('name').head(6).round(2).to_string(index=False));print('WORST');print(r.sort_values('t').drop_duplicates('name').head(8).round(2).to_string(index=False))
