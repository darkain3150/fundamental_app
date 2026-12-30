"""v8 = v4 + multi-day core (H), extra size after inside/wide days (S), retest entries (R), 10:30-London fade (X).
usage: python v8.py DATA_DIR build | sets PART | show | stress | mc | causal"""
import sys,warnings,pickle,itertools;warnings.filterwarnings('ignore')
import engine as E,logic_v2 as V,swing as W,improve as I_,ideas as ID,book as B,pandas as pd,numpy as np
from v7 import row
def make(R,end='2027-01-01',extra=0.,seed=0,start='2024-01-01'):
    d=E.load(R,start,end);M=E.Mkt(ID.null(d,seed) if seed else d);b=B.Book(M);s=V.signals(M);q=ID.I(M);C1=W.Ctx(M,60);n=len(M.o)
    def put(nm,L,ST):
        L=L.copy();L[:,3]-=extra;b.add(nm,L,ST)
    for c in 'ACDE':put(c,*I_.variant(M,s,c,C1))
    vs=sum(np.sign(M.D.c.shift()-M.D.c.shift().rolling(k).mean()).fillna(0) for k in (3,5,10,20,50)).to_numpy()
    # H: all five MAs agree -> enter 09:05 JST, stop 1 ATR trailing 1 ATR, hold until Friday close at most
    k=(np.abs(vs)==5)&~np.isnan(M.atr);i=np.minimum(M.at(q.dk,q.rs),n-1)[k];sD,sS=np.zeros(n),np.zeros(n);sD[i]=np.sign(vs[k]);sS[i]=M.atr[k];na=np.full(n,np.nan)
    put('H',*W.group(M.o,M.h,M.l,M.c,M.dk.astype(np.int64),sD,sS,np.zeros(n),0.,na,na,np.zeros(n),C1.fc,1.,0,0.,0.))
    # S: second A unit on days following an inside day or a wide-range day
    rg=M.D.h-M.D.l;sp=(((M.D.h<M.D.h.shift())&(M.D.l>M.D.l.shift()))|(rg/M.D.atr>1.3)).shift().fillna(False).to_numpy(bool)
    L,ST=I_.variant(M,s,'A',C1);put('S',L[sp[M.dk[L[:,0].astype(int)]]],ST)
    def from_trades(nm,t,xt):
        f=t.f.astype(int).to_numpy();T=np.zeros(len(t));return f
    # R: early range (01:00-03:05) broken by a closed 15m bar -> buy/sell limit back at the level
    H_,L_,st=q.levels((60,185));c=q.b.c.to_numpy();d_=q.bd;live=q.same&(q.bm>st[d_])&(q.bm<1200);pc=np.r_[np.nan,c[:-1]];up=live&(c>H_[d_]+.05*q.ba)&(pc<=H_[d_]+.05*q.ba);dn=live&(c<L_[d_]-.05*q.ba)&(pc>=L_[d_]-.05*q.ba)
    D=np.where(up,1,np.where(dn,-1,0));o=q.mk(q.nx,q.mode(D,d_,'with'),d_,.3*q.ba,.6*q.ba,type=2,px=np.where(up,H_[d_],L_[d_]),exp=np.maximum(np.minimum(q.nx+240,q.eod[d_]-60),q.nx));t1=M.run(o[o.i<o.xt])
    # X: fade the 11:30-12:30 server move for up to 3h
    P=lambda m:M.o[np.minimum(M.at(q.dk,m),n-1)];mv=(P(750)-P(690))/M.atr;i=M.at(q.dk,750);z=np.abs(mv)/pd.Series(np.abs(mv)).shift().rolling(40,min_periods=15).median().to_numpy()
    o=q.mk(i,np.where(z>1,-np.sign(mv),0),q.dk,.3*M.atr,0*M.atr,xt=np.minimum(i+180,q.eod));t2=M.run(o[o.i<o.xt])
    for nm,t in (('R',t1),('X',t2)):
        a=t[['f','x','D','pnl','sl','p']].to_numpy();ST=np.full(n,np.nan)
        for r in a:ST[int(r[0]):int(r[1])+1]=r[5]-r[2]*r[4]
        put(nm,np.c_[a,np.ones(len(a)),np.arange(len(a))],ST)
    return b.done()
SETS={('v4+'+''.join(c)) if c else 'v4':{x:1 for x in 'ACDE'+''.join(c)} for r in range(5) for c in itertools.combinations('HSRX',r)}
KS=[(.07,.0105),(.10,.0105),(.10,.014)]
if __name__=='__main__':
    R,w=sys.argv[1:3];pd.set_option('display.width',240)
    if w=='build':pickle.dump(make(R),open(R+'/v8.pkl','wb'))
    if w=='sets':
        b=pickle.load(open(R+'/v8.pkl','rb'));r=[]
        for n in list(SETS)[int(sys.argv[3])::4]:
            for k,rm in KS:
                for l,a,c in (('24-25',0,24),('2026',24,34),('34m',0,34)):r.append(dict(set=n,k=k,rmax=rm,per=l,**row(b,SETS[n],k,a,c,starts=(range(0,24,3) if l=='34m' else None),rm=rm)))
                mr=[b.path(SETS[n],k=k,rmax=rm,i0=i,i1=i+1).ret.iloc[0] for i in range(34)];r[-1]['mr']=mr          # each month from 10M: used by the walk-forward chooser
        pd.DataFrame(r).to_pickle(f'{R}/v8s_{sys.argv[3]}.pkl')
    if w=='show':
        b=pickle.load(open(R+'/v8.pkl','rb'));r=pd.concat([pd.read_pickle(f'{R}/v8s_{i}.pkl') for i in range(4)]);x=r.drop(columns='mr')
        a=x[x.per=='34m'].set_index(['set','k','rmax']).join(x[x.per=='24-25'].set_index(['set','k','rmax'])[['mean','win']],rsuffix='_2425').join(x[x.per=='2026'].set_index(['set','k','rmax'])[['mean','win']],rsuffix='_26').drop(columns=['per','of'])
        print(a.sort_values('mean',ascending=False).round(4).to_string())
        z=r[r.per=='34m'].reset_index(drop=True);Q=np.array(z.mr.tolist())
        for warm in (9,12):
            bal=1e7;o=[];ch=[]
            for m in range(warm,34):
                j=int(np.argmax(Q[:,:m].mean(1)));c=z.loc[j];p=None
                mu=np.array([float(SETS[c['set']].get(n,0)) for n in b.names]);M=b.M
                e,mn,wd,_,nt,_=B.acct(M.o,M.h,M.l,M.c,b.ud,b.L,b.ls,b.STm,mu,bal,1e7,c.k,.15,c.rmax,0.,b.b[m],b.b[m+1],.035,.93,.021,1.15);o.append((e/bal-1,mn/1e7,wd,nt));bal=min(e,1e7);ch.append(c['set'])
            o=np.array(o);v=b.path(SETS['v4'],i0=warm);print(f'WALK-FORWARD from month {warm+1}: n={len(o)} mean {o[:,0].mean():.4f} (v4 same months {v.ret.mean():.4f}) pos {(o[:,0]>0).sum()} hit4 {(o[:,0]>=.04).sum()} (v4 {(v.ret>=.04).sum()}) min_eq {o[:,1].min():.4f} worst_day {o[:,2].min():.4f} | last10 {o[-10:,0].mean():.4f} (v4 {v.ret[-10:].mean():.4f}) |',pd.Series(ch).value_counts().to_dict())
        b.path({n:1 for n in b.names},k=.07);print(b.trades(34,True).round(1).to_string())
    FS=SETS['v4+HSX']
    if w=='mc':
        b=pickle.load(open(R+'/v8.pkl','rb'));M=b.M
        for nm,S_,k in (('v4',SETS['v4'],.07),('v8',FS,.04),('v8',FS,.05),('v8',FS,.07),('v8',FS,.10)):
            g=np.random.default_rng(4);mu=np.array([float(S_.get(n,0)) for n in b.names]);Y=[]
            for y in range(500):
                bal=1e7;rr=[];mn=1.;wd=0.;out=0.
                for i in g.integers(0,34,12):
                    e,m_,d,_,_,_=B.acct(M.o,M.h,M.l,M.c,b.ud,b.L,b.ls,b.STm,mu,bal,1e7,k,.15,.0105,0.,b.b[i],b.b[i+1],.035,.93,.021,1.15);rr.append(e/bal-1);out+=max(e-1e7,0)/1e7;bal=min(e,1e7);mn=min(mn,m_/1e7);wd=min(wd,d)
                Y.append((np.mean(rr),out,(np.array(rr)>=.04).sum(),mn,wd))
            Y=np.array(Y);p=b.path(S_,k=k);q=b.path(S_,k=k,i0=24);print(nm,'k',k,'| 34m mean %.4f 2026 %.4f | MC mean %.3f P(>=5%%) %.2f withdrawn median %.2f 5pct %.2f months>=4%% %.1f/12 P(eq<9.4M) %.2f min_eq %.4f worst_day %.4f'%(p.ret.mean(),q.ret.mean(),Y[:,0].mean(),(Y[:,0]>=.05).mean(),np.median(Y[:,1]),np.quantile(Y[:,1],.05),Y[:,2].mean(),(Y[:,3]<.94).mean(),Y[:,3].min(),Y[:,4].min()))
    if w=='stress':
        r=[]
        for x in (.2,.5):
            b=make(R,extra=x)
            for l,a,c in (('24-25',0,24),('2026',24,34),('34m',0,34)):r+=[dict(extra=x,set=n,k=k,per=l,**row(b,S_,k,a,c)) for n,S_,k in (('v4',SETS['v4'],.07),('v8',FS,.07),('v8',FS,.05))]
        print(pd.DataFrame(r).drop(columns='avg_start').round(4).to_string())
    if w=='null':
        for sd in (21,22,23):
            b=make(R,seed=sd);print('null seed',sd,{n:round(row(b,SETS[n],.07,0,34)['mean'],4) for n in ('v4','v4+HSX')})
    if w=='final':
        b=pickle.load(open(R+'/v8.pkl','rb'));r=[]
        for k in (.05,.07):
            for l,a,c in (('2024',0,12),('2025',12,24),('2026',24,34),('34m',0,34)):r.append(dict(set='v8',k=k,per=l,**row(b,FS,k,a,c)))
            a=[b.path(FS,k=k,i0=i,i1=min(i+12,34)) for i in range(29)];print('k',k,'starts>=5%%: %d/29 avg %.4f worst start %.4f min_eq %.4f worst_day %.4f open_risk %.4f'%(sum(x.ret.mean()>=.05 for x in a),np.mean([x.ret.mean() for x in a]),min(x.ret.mean() for x in a),min(x.min_eq.min() for x in a),min(x.worst_day.min() for x in a),max(x.open_risk.max() for x in a)))
        for l,a,c in (('2024',0,12),('2025',12,24),('2026',24,34)):r.append(dict(set='v4',k=.07,per=l,**row(b,SETS['v4'],.07,a,c)))
        print(pd.DataFrame(r).drop(columns='avg_start').round(4).to_string())
        for k in (.05,):
            p=b.path(FS,k=k);print(p.set_index('m').ret.round(3).to_dict());print(b.trades(34).round(2).to_dict());print(b.trades(34,True).round(1).to_string())
    if w=='causal':
        F=pickle.load(open(R+'/v8.pkl','rb'));bad=n_=0
        for cut in ('2025-04-02','2026-05-06'):
            c=make(R,cut);N=len(c.M.o)
            for n in F.names:
                x=F.L[F.ls==F.names.index(n)];z=c.L[c.ls==c.names.index(n)];x=x[x[:,1]<N-8000];z=z[z[:,1]<N-8000];n_+=len(x);bad+=x.shape!=z.shape or not np.allclose(x[:,:7],z[:,:7])
        print('causality mismatches',bad,'legs compared',n_)
