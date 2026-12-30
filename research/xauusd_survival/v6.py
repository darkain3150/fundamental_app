"""v6: structure-aware book (hedges, variable exits, size by H4 stretch).
usage: python v6.py DATA_DIR build | design 0..3 | final | mc"""
import sys,warnings,pickle;warnings.filterwarnings('ignore')
import engine as E,logic_v2 as V,swing as W,book as B,pandas as pd,numpy as np
PICK={(60,'T1-brk',('angle','none',0,.5)):'T',(240,'B1-break',('price',0,'none',0)):'B4',(240,'T2-counter',('sar',2.5,'climax',.5)):'CT',
 (60,'R1-fade',('struct','sar',.5)):'RF',(60,'R2-preposition',('price','sar',0.,'swing')):'PRE',(240,'T1-fib',('angle','sar',0,0.)):'FIB'}
def make(R,end='2027-01-01',extra=0.):
    M=E.Mkt(E.load(R,'2024-01-01',end));b=B.Book(M);s=V.signals(M);C={t:W.Ctx(M,t) for t in (60,240)};n=len(M.o)
    dv={c:W.context(M,s[c],C[60],C[240]).h4_dev.to_numpy() for c in 'ACDE'}
    des=np.concatenate([dv[c][(s[c].ts<'2026-01-01').to_numpy()] for c in 'ACDE']);th=float(np.nanmedian(des));b.th=th
    def put(name,L,ST):
        L=L.copy();L[:,3]-=extra;b.add(name,L,ST)
    # D with variable exit: H1 SAR trailing, may stay over night, flat before weekend
    t=s['D'];f=np.minimum(t.f.astype(int)+1,n-2).to_numpy();sD,sS,sT=np.zeros(n),np.zeros(n),np.zeros(n);sD[f]=t.D;sS[f]=t.sl;X=C[60].X
    Dv,DST=W.group(M.o,M.h,M.l,M.c,C[60].night,sD,sS,sT,0.,C[60].m1(np.where(X.sardir>0,X.sar,0.)),C[60].m1(np.where(X.sardir<0,X.sar,1e9)),np.zeros(n),C[60].fc,0,0,0.,0.)
    wt=pd.Series(np.where(dv['D']>=th,1.,.5),index=f);wt=wt[~wt.index.duplicated()]
    for c in 'ACDE':
        a=s[c][['f','x','D','pnl','sl','p']].to_numpy();ST=np.full(n,np.nan)
        for r in a:ST[int(r[0]):int(r[1])+1]=r[5]-r[2]*r[4]
        for suf,w in (('',np.ones(len(a))),('w',np.where(dv[c]>=th,1.,.5))):put(c+suf,np.c_[a,w,np.arange(len(a))],ST)
    put('Dv',Dv,DST);z=Dv.copy();z[:,6]*=wt.reindex(z[:,0].astype(int)).to_numpy();put('Dvw',z,DST)
    for T in (60,240):
        for fam,par,D,sl,tp,kw in W.families(C[T]):
            if (T,fam,par) in PICK:put(PICK[(T,fam,par)],*C[T].run(D,sl,tp,**kw))
    return b.done()
o=lambda s,**k:{**{x:1 for x in s.split()},**k}
SETS={'v4':o('A C D E'),'v4 Dv':o('A C Dv E'),'v4 w':o('Aw Cw Dw Ew'),'v4 Dv w':o('Aw Cw Dvw Ew')}
for n,base in (('Dv','A C Dv E'),('Dvw','Aw Cw Dvw Ew')):
    SETS.update({n+'+B4':o(base+' B4'),n+'+T':o(base+' T'),n+'+T+B4':o(base+' T B4'),n+'+PRE':o(base+' PRE'),n+'+B4+PRE':o(base+' B4 PRE'),n+'+B4+CT':o(base+' B4 CT'),n+'+B4+RF':o(base+' B4 RF'),n+'+all.5':o(base+' T B4',CT=.5,RF=.5,PRE=.5,FIB=.5),n+'+all':o(base+' T B4 CT RF PRE FIB')})
def row(P,E1=None):
    p=P[0];return dict(mean=p.ret.mean(),avg_start=np.mean([q.ret.mean() for q in P]),hit4=(p.ret>=.04-1e-9).sum(),pos=(p.ret>0).sum(),of=len(p),med=p.ret.median(),worst_m=min(q.ret.min() for q in P),min_eq=min(q.min_eq.min() for q in P),worst_day=min(q.worst_day.min() for q in P),risk=max(q.open_risk.max() for q in P),hedged_h=p.hedged_min.sum()/60,n=p.n.sum(),withdrawn=np.maximum(p.start*(1+p.ret)-1,0).sum())
if __name__=='__main__':
    R,w=sys.argv[1:3];pd.set_option('display.width',260)
    if w=='build':b=make(R);pickle.dump(b,open(R+'/v6.pkl','wb'));print('h4_dev threshold (design median)',round(b.th,3),b.names)
    if w=='design':
        b=pickle.load(open(R+'/v6.pkl','rb'));z=int(sys.argv[3]);r=[]
        for n in list(SETS)[z::4]:
            for k in (.05,.07,.1,.14):
                for tg in (0.,.04):r.append(dict(set=n,k=k,tgt=tg,**row([b.path(SETS[n],k=k,tgt=tg,i0=i,i1=24) for i in (0,3,6,9,12)])))
        pd.DataFrame(r).to_pickle(f'{R}/v6d_{z}.pkl')
    FS,FK=SETS['Dvw+B4+PRE'],.07          # frozen on 2024-25
    if w=='final':
        b=pickle.load(open(R+'/v6.pkl','rb'));r=[]
        for n in ('Dvw+B4+PRE','v4','v4 w','v4 Dv w','Dvw+PRE','Dvw+B4'):
            for l,a,c in (('24-25',0,24),('2026 fresh',24,34),('34m',0,34)):r.append(dict(set=n,per=l,**row([b.path(SETS[n],k=FK,i0=a,i1=c)])))
        print(pd.DataFrame(r).drop(columns='avg_start').round(4).to_string());p=b.path(FS,k=FK);print(p.round(4).to_string())
        a=[b.path(FS,k=FK,i0=i,i1=min(i+12,34)) for i in range(29)];print(pd.DataFrame([dict(start=q.m[0],of=len(q),mean=q.ret.mean(),hit4=(q.ret>=.04).sum(),min_eq=q.min_eq.min(),worst_day=q.worst_day.min()) for q in a]).round(4).T.to_string());print('starts>=5%%: %d/29'%sum(q.ret.mean()>=.05 for q in a))
        L=pd.DataFrame(b.L,columns='f x D pnl d p w g'.split());L['s']=b.ls;L['late']=L.f>=b.b[24];L['R']=L.pnl/L.d*L.w
        g=L.groupby(['s','g','late']).R.sum().reset_index();g['s']=[b.names[i] for i in g.s];q=g.groupby(['s','late']).R.agg(['size','mean',lambda x:x.mean()/x.std()*len(x)**.5]).unstack();q.columns=['n_24','n_26','R_24','R_26','t_24','t_26'];print(q.round(2).to_string())
    if w=='stress':
        r=[]
        for x in (.2,.5):
            b=make(R,extra=x)
            for l,a,c in (('24-25',0,24),('2026 fresh',24,34),('34m',0,34)):r.append(dict(extra=x,per=l,**row([b.path(FS,k=FK,i0=a,i1=c)])))
        print(pd.DataFrame(r).drop(columns='avg_start').round(4).to_string())
    if w=='causal':
        full=pickle.load(open(R+'/v6.pkl','rb'));bad=0;tot=0
        for cut in ('2025-04-02','2026-05-06'):
            c=make(R,cut);N=len(c.M.o)
            for n in FS:
                i=full.names.index(n);a=full.L[full.ls==i];z=c.L[c.ls==c.names.index(n)];q=min(len(a[a[:,1]<N-1500]),len(z));cols=[0,1,2,3,4,5]+([6] if cut>'2026' else [])
                bad+=0 if np.allclose(a[:q][:,cols],z[:q][:,cols]) else 1;tot+=q
        print('causality: strategies mismatching',bad,'| legs compared',tot)
    if w=='mc':
        b=pickle.load(open(R+'/v6.pkl','rb'));g=np.random.default_rng(2);mu=np.array([float(FS.get(n,0)) for n in b.names]);M=b.M;Y=[]
        for y in range(500):
            bal=1e7;rr=[];mn=1.;wd=0;out=0
            for i in g.integers(0,34,12):
                e,m_,d,_,_,_=B.acct(M.o,M.h,M.l,M.c,b.ud,b.L,b.ls,b.STm,mu,bal,1e7,FK,.15,.0105,0.,b.b[i],b.b[i+1],.035,.93,.021,1.15);rr.append(e/bal-1);out+=max(e-1e7,0)/1e7;bal=min(e,1e7);mn=min(mn,m_/1e7);wd=min(wd,d)
            Y.append((np.mean(rr),out,(np.array(rr)>=.04).sum(),mn,wd))
        Y=np.array(Y);print('month bootstrap: mean %.3f 5pct %.3f P(12m>=5%%) %.2f | withdrawn/yr median %.2f 5pct %.2f | avg months>=4%% %.1f/12, all 12: %.3f | min_eq %.4f worst_day %.4f'%(Y[:,0].mean(),np.quantile(Y[:,0],.05),(Y[:,0]>=.05).mean(),np.median(Y[:,1]),np.quantile(Y[:,1],.05),Y[:,2].mean(),(Y[:,2]==12).mean(),Y[:,3].min(),Y[:,4].min()))
    if w=='trades':     # avg pips per trade and trades per month
        b=pickle.load(open(R+'/v6.pkl','rb'));r=[]
        for n,k,tg in (('v4',.07,0.),('Dvw+B4+PRE',.07,0.)):
            for l,a,c in (('34m',0,34),('24-25',0,24),('2026 fresh',24,34)):
                p=b.path(SETS[n],k=k,tgt=tg,i0=a,i1=c);t=b.trades(c-a);assert t.trades==p.n.sum()
                if l=='2026 fresh' or l=='24-25' or l=='34m':r.append(dict(set=n,per=l,mean=p.ret.mean(),**t))
            b.path(SETS[n],k=k,tgt=tg,i0=0,i1=34);print(n);print(b.trades(34,True).round(2).to_string())
        print(pd.DataFrame(r).round(3).to_string())
