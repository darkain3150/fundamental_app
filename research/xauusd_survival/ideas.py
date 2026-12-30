"""Hypothesis families about WHY price moves (trapped traders, fixes, news, levels, day type...).
usage: python ideas.py DATA_DIR SEED PART     SEED 0 = real data, >0 = direction-scrambled null"""
import sys,warnings;warnings.filterwarnings('ignore')
import engine as E,logic as G,logic_v2 as V,features as F,pandas as pd,numpy as np
def null(d,seed):
    src=open('scan_features.py').read();a=src.index('def null');ns=dict(np=np);exec(src[a:src.index('def scan')],ns);return ns['null'](d,seed)
class I:
    def __init__(s,M):
        s.M=M;s.years=sorted(M.ts.dt.year.unique());s.dk=np.arange(M.nd);s.v=V.vote_of(M);last=pd.Series(np.arange(len(M.o))).groupby(M.dk).last().to_numpy();s.last=last
        s.eod=np.minimum(M.at(s.dk,1410),last);s.rs=G.reset_minute(M.days)+5;s.b=F.frame(M,15);b=s.b;s.nx=np.minimum(b.nx.to_numpy(),len(M.o)-1);s.bd=M.dk[s.nx];s.bm=M.mod[s.nx];s.same=b.index.normalize()==M.days[s.bd]
        s.at=M.atr;s.ba=M.atr[s.bd];s.res=[]
    def add(s,fam,par,df):
        df=df[(df.i<df.xt)&np.isfinite(df.sl)];t=s.M.run(df)
        if len(t)<40:return t
        y=t.ts.dt.year;R=t.R;s.res.append(dict(fam=fam,par=par,n=len(t),R=R.mean(),t=R.mean()/R.std()*len(R)**.5,win=(R>0).mean(),pips=t.pnl.mean()*10,**{f'R{k}':R[y==k].mean() for k in s.years},L=R[t.D>0].mean(),S=R[t.D<0].mean(),nS=(t.D<0).mean(),hrs=((t.x-t.f).median())/60));return t
    def mode(s,D,day,m):   # any / with daily vote / against daily vote
        v=s.v[day];return D if m=='any' else np.where(D==v,D,0) if m=='with' else np.where(D==-v,D,0)
    def mk(s,i,D,day,sl,tp,xt=None,type=0,px=0.,exp=0,trail=0.,be=0.):
        k=(D!=0)&~np.isnan(s.at[day]);xt=s.eod[day] if xt is None else xt
        d=pd.DataFrame(dict(i=i,D=D,type=type,px=px,sl=sl,tp=tp,exp=exp,xt=xt,trail=trail,be=be));return d[k]
    def levels(s,nm):
        M=s.M
        if nm=='pd':return M.D.h.shift().to_numpy(),M.D.l.shift().to_numpy(),s.rs
        a,b=nm;g=M.rng(a,b);return g.h.to_numpy(),g.l.to_numpy(),np.maximum(b,s.rs)
LV={'pd':'pd','asia':(60,600),'early':(60,185),'preNY':(60,930)}
def failed_break(s):
    b=s.b;c,h,l=b.c.to_numpy(),b.h.to_numpy(),b.l.to_numpy();d=s.bd
    for ln,lv in LV.items():
        H,L,st=s.levels(lv);H,L=H[d],L[d];live=s.same&(s.bm>st[d])&(s.bm<1260) if ln!='x' else 0
        key=pd.Series(d);mxh=pd.Series(np.where(live,h,-1e9)).groupby(key).cummax().to_numpy();mnl=pd.Series(np.where(live,l,1e9)).groupby(key).cummin().to_numpy()
        pc=np.r_[np.nan,c[:-1]]
        for ex in (.03,.1):
            up=live&(mxh>H+ex*s.ba)&(c<H)&(pc>=H);dn=live&(mnl<L-ex*s.ba)&(c>L)&(pc<=L)
            for sl in ('ext',.3):
                S=np.where(up,mxh-c,c-mnl)+.05*s.ba if sl=='ext' else .3*s.ba;S=np.clip(S,.1*s.ba,.8*s.ba)
                for tp in (1.5,3,0):
                    for m in ('any','with','against'):s.add('failed-break '+ln,(ex,sl,tp,m),s.mk(s.nx,s.mode(np.where(up,-1,np.where(dn,1,0)),d,m),d,S,tp*S))
def stop_reverse(s):
    sg=V.signals(s.M);M=s.M
    for c in 'ACDE':
        t=sg[c];k=(t.R<=-1).to_numpy();x=np.minimum(t.x.astype(int).to_numpy()+1,len(M.o)-1)[k];d=M.dk[x];D=-t.D.to_numpy()[k];ok=M.mod[x]<1320
        for sl in (.15,.3,.5):
            for tp in (1,2,0):s.add('reverse-after-stop '+c,(sl,tp),s.mk(x,np.where(ok,D,0),d,sl*s.at[d],tp*sl*s.at[d]))
        p=t.p.to_numpy()[k]
        for sl in (.2,.3):
            for tp in (1,2):s.add('re-entry-after-stop '+c,(sl,tp),s.mk(x,np.where(ok,-D,0),d,sl*s.at[d],tp*sl*s.at[d],type=1,px=p,exp=np.maximum(s.eod[d]-120,x)))
def retest(s):
    M=s.M
    for ln,lv in LV.items():
        H,L,st=s.levels(lv);c=s.b.c.to_numpy();d=s.bd;live=s.same&(s.bm>st[d])&(s.bm<1200);pc=np.r_[np.nan,c[:-1]]
        for ex in (.05,.15):
            up=live&(c>H[d]+ex*s.ba)&(pc<=H[d]+ex*s.ba);dn=live&(c<L[d]-ex*s.ba)&(pc>=L[d]-ex*s.ba);D=np.where(up,1,np.where(dn,-1,0));lvl=np.where(up,H[d],L[d])
            for sl in (.15,.3):
                for tp in (1,2,3):
                    for m in ('any','with'):s.add('retest '+ln,(ex,sl,tp,m),s.mk(s.nx,s.mode(D,d,m),d,sl*s.ba,tp*sl*s.ba,type=2,px=lvl,exp=np.maximum(np.minimum(s.nx+240,s.eod[d]-60),s.nx)))
def day_type(s):
    M=s.M;D_=M.D;rg=(D_.h-D_.l);r=rg/D_.atr;pr=r.shift().to_numpy();nr4=(rg==rg.rolling(4).min()).shift().fillna(False).to_numpy(bool);ins=((D_.h<D_.h.shift())&(D_.l>D_.l.shift())).shift().fillna(False).to_numpy(bool);clv=((D_.c-D_.l)/rg*2-1).shift().to_numpy()
    i=M.at(s.dk,s.rs);o=M.o[np.minimum(i,len(M.o)-1)];H,L=D_.h.shift().to_numpy(),D_.l.shift().to_numpy()
    for n,k in (('narrow',pr<.7),('NR4',nr4),('inside',ins),('wide',pr>1.3)):
        for sl in (.3,.5):
            for tp in (1,2,0):
                for m in ('any','with'):
                    s.add('day-type break '+n,(sl,tp,m),pd.concat([s.mk(i,s.mode(np.where(k&((o+E.SP<px) if q>0 else (o>px)),q,0),s.dk,m),s.dk,sl*s.at,tp*sl*s.at,type=1,px=px,exp=M.at(s.dk,1260)) for q,px in ((1,H+E.SP),(-1,L))]))
        for sl in (.3,.6):
            for sg in (1,-1):s.add('day-type close-drive '+n,(sl,sg),s.mk(i,np.where(k&(np.abs(clv)>.5),sg*np.sign(clv),0).astype(int),s.dk,sl*s.at,0*s.at))
def clock(s):
    M=s.M;P=lambda m:M.o[np.minimum(M.at(s.dk,m),len(M.o)-1)]
    for nm,a,b in (('london-open',540,600),('preUS',780,925),('US-news-15:30',930,935),('US-news30',930,960),('cash-open',990,1005),('LBMA-fix',960,1020),('fix-10:30L',690,750),('late',1080,1200)):
        mv=(P(b)-P(a))/s.at;i=M.at(s.dk,b);z=np.abs(mv)/pd.Series(np.abs(mv)).shift().rolling(40,min_periods=15).median().to_numpy()
        for th in (1.,2.):
            for sg in (1,-1):
                for hold in (60,180,999):
                    for sl in (.15,.3):s.add(('follow ' if sg>0 else 'fade ')+nm,(th,hold,sl),s.mk(i,np.where(z>th,sg*np.sign(mv),0),s.dk,sl*s.at,0*s.at,xt=np.minimum(i+hold,s.eod)))
def round_level(s):
    c=s.b.c.to_numpy();h,l=s.b.h.to_numpy(),s.b.l.to_numpy();pc=np.r_[np.nan,c[:-1]];d=s.bd;live=s.same&(s.bm>s.rs[d])&(s.bm<1260)
    for st in (25.,50.,100.):
        lvu=np.ceil(pc/st)*st;lvd=np.floor(pc/st)*st;tu,td=live&(h>=lvu),live&(l<=lvd)
        for kind in ('fade','break'):
            D=np.where(tu&(c<lvu),-1,np.where(td&(c>lvd),1,0)) if kind=='fade' else np.where(tu&(c>lvu),1,np.where(td&(c<lvd),-1,0))
            for sl in (.15,.3):
                for tp in (1,2):
                    for m in ('any','with','against'):s.add(f'round ${st:.0f} {kind}',(sl,tp,m),s.mk(s.nx,s.mode(D,d,m),d,sl*s.ba,tp*sl*s.ba))
def swing_days(s):
    M=s.M;c=M.D.c;i=M.at(s.dk,s.rs);N=len(M.o)
    for nm,D in [(f'mom{k}',np.sign(c.shift()-c.shift(k+1))) for k in (1,3,5,10,20)]+[('vote',pd.Series(s.v)),('vote5',pd.Series(np.where(np.abs(sum(np.sign(c.shift()-c.shift().rolling(k).mean()).fillna(0) for k in (3,5,10,20,50)))==5,s.v,0)))]:
        D=np.nan_to_num(np.asarray(D,float))
        for hd in (2,5):
            j=np.minimum(s.dk+hd-1,M.nd-1);dow=M.days.dayofweek.to_numpy()
            fri=np.array([next((q for q in range(a,b+1) if dow[q]==4),b) for a,b in zip(s.dk,j)]);xt=s.eod[fri]     # flat before the weekend
            for sl,tr in ((.5,0),(1.,0),(1.,1.)):
                for sg in (1,-1):s.add(('hold-days ' if sg>0 else 'fade-days ')+nm,(hd,sl,tr),s.mk(i,sg*D,s.dk,sl*s.at,0*s.at,xt=xt,trail=tr*s.at))
def patterns(s):
    b=s.b;c,h,l,o=(b[k].to_numpy() for k in 'chlo');d=s.bd;live=s.same&(s.bm>s.rs[d])&(s.bm<1260);rv=b.rvol.to_numpy();rng=h-l;A=b.atr.to_numpy()
    X=F.frame(s.M,60);j=np.maximum(np.searchsorted(X.nx.to_numpy(),b.nx.to_numpy(),side='right')-1,0);sh,sl_=X.sh.to_numpy()[j],X.sl.to_numpy()[j]
    clo=(c-l)/np.where(rng>0,rng,1)
    sig={'double-top/bottom':np.where((np.abs(h-sh)<.07*s.ba)&(clo<.35),-1,np.where((np.abs(l-sl_)<.07*s.ba)&(clo>.65),1,0)),
         'swing-sweep':np.where((h>sh+.02*s.ba)&(c<sh)&(clo<.4),-1,np.where((l<sl_-.02*s.ba)&(c>sl_)&(clo>.6),1,0)),
         'volume-climax':np.where((rv>2.5)&(rng>2*A)&(clo<.35)&(h>=b.h.rolling(48).max().to_numpy()),-1,np.where((rv>2.5)&(rng>2*A)&(clo>.65)&(l<=b.l.rolling(48).min().to_numpy()),1,0)),
         'thrust-bar':np.where((rv>1.5)&(rng>1.8*A)&(clo>.8),1,np.where((rv>1.5)&(rng>1.8*A)&(clo<.2),-1,0)),
         'quiet-then-break':np.where((b['squeeze'].to_numpy()<.75)&(c>b.h.rolling(16).max().shift().to_numpy()),1,np.where((b['squeeze'].to_numpy()<.75)&(c<b.l.rolling(16).min().shift().to_numpy()),-1,0)),
         'vwap-reclaim':np.where((c>b.vwap)&(np.r_[np.nan,c[:-1]]<=b.vwap.shift()),1,np.where((c<b.vwap)&(np.r_[np.nan,c[:-1]]>=b.vwap.shift()),-1,0))}
    for n,D in sig.items():
        D=np.where(live,D,0)
        for q in (.15,.3):
            for tp in (1,2,0):
                for m in ('any','with','against'):s.add('pattern '+n,(q,tp,m),s.mk(s.nx,s.mode(D,d,m),d,q*s.ba,tp*q*s.ba))
PARTS=[[failed_break,day_type],[retest,clock],[round_level,swing_days,stop_reverse],[patterns]]
if __name__=='__main__':
    R,seed,part=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);d=E.load(R,'2019-01-01','2027-01-01');s=I(E.Mkt(null(d,seed) if seed else d))
    for f in PARTS[part]:f(s)
    pd.DataFrame(s.res).to_pickle(f'{R}/idea_{seed}_{part}.pkl')
