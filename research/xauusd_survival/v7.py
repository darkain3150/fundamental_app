"""v7 = v4 + loss filter (skip when >=2 of: split MA vote, contracting ATR, H1 range) + structural stop for A.
usage: python v7.py DATA_DIR build | design | final | stress | mc | causal"""
import sys,warnings,pickle;warnings.filterwarnings('ignore')
import engine as E,logic_v2 as V,swing as W,losses as Z,improve as I,book as B,pandas as pd,numpy as np
def bad_count(X):return (X.vote_strength<=1).astype(int)+(X.atr_chg<.95).astype(int)+(X.h1_er<.15).astype(int)
def make(R,end='2027-01-01',extra=0.,start='2024-01-01'):
    M=E.Mkt(E.load(R,start,end));b=B.Book(M);s=V.signals(M);C1,C4=W.Ctx(M,60),W.Ctx(M,240);t,X=Z.state(M,s,C1,C4);bad=bad_count(X);b.sig=t.assign(bad=bad);n=len(M.o)
    f=np.minimum(s['D'].f.astype(int)+1,n-2).to_numpy();sD,sS=np.zeros(n),np.zeros(n);sD[f]=s['D'].D;sS[f]=s['D'].sl;Q=C1.X
    Dv,DS=W.group(M.o,M.h,M.l,M.c,C1.night,sD,sS,np.zeros(n),0.,C1.m1(np.where(Q.sardir>0,Q.sar,0.)),C1.m1(np.where(Q.sardir<0,Q.sar,1e9)),np.zeros(n),C1.fc,0,0,0.,0.)
    leg={c:I.variant(M,s,c,C1) for c in 'ACDE'};leg['Ah']=I.variant(M,s,'A',C1,sl='h1');dmap=pd.Series(bad[t.s=='D'].to_numpy(),index=f);dmap=dmap[~dmap.index.duplicated()]
    for nme,(L,ST) in {**leg,'Dv':(Dv,DS)}.items():
        c=nme[0];q=dmap.reindex(L[:,0].astype(int)).to_numpy() if nme=='Dv' else bad[t.s==c].to_numpy()[L[:,7].astype(int)]
        L=L.copy();L[:,3]-=extra
        b.add(nme,L,ST);k=q<=1;b.add(nme+'f',L[k],ST);z=L[k].copy();z[:,6]*=np.where(q[k]==0,1.,.6);b.add(nme+'g',z,ST)
    return b.done()
o=lambda s:{x:1 for x in s.split()}
SETS={'v4':o('A C D E'),'filter':o('Af Cf Df Ef'),'filter+size':o('Ag Cg Dg Eg'),'Ah':o('Ah C D E'),'filter+Ah':o('Ahf Cf Df Ef'),'filter+Ah+size':o('Ahg Cg Dg Eg'),'filter+Ah+Dv':o('Ahf Cf Dvf Ef'),'filter+Dv':o('Af Cf Dvf Ef')}
def row(b,S,k,a=0,c=24,starts=None,rm=.0105):
    P=[b.path(S,k=k,rmax=rm,i0=i,i1=c) for i in (starts or [])];p=b.path(S,k=k,rmax=rm,i0=a,i1=c);t=b.trades(c-a);P=P or [p]
    return dict(mean=p.ret.mean(),avg_start=np.mean([q.ret.mean() for q in P]),hit4=(p.ret>=.04-1e-9).sum(),pos=(p.ret>0).sum(),of=c-a,worst_m=p.ret.min(),min_eq=min(q.min_eq.min() for q in P),worst_day=min(q.worst_day.min() for q in P),win=t['win%'],pips=t.avg_pips,per_month=t['trades/month'],withdrawn=np.maximum(p.start*(1+p.ret)-1,0).sum())
FS,FK,FR=None,None,None
if __name__=='__main__':
    R,w=sys.argv[1:3];pd.set_option('display.width',230)
    if w=='build':pickle.dump(make(R),open(R+'/v7.pkl','wb'))
    if w=='design':
        b=pickle.load(open(R+'/v7.pkl','rb'));print(pd.DataFrame([dict(set=n,k=k,rmax=r,**row(b,S,k,starts=(0,3,6,9,12),rm=r)) for n,S in SETS.items() for k in (.07,.1) for r in (.0105,.014)]).sort_values('avg_start',ascending=False).round(4).to_string())
    FS,FK,FR=SETS['filter+Ah+size'],.10,.014        # frozen on 2024-25 (goal: win rate; best return among the higher-win-rate sets)
    if w=='final':
        b=pickle.load(open(R+'/v7.pkl','rb'));r=[]
        for n,S,k,rm in (('v4',SETS['v4'],.07,.0105),('v7',FS,FK,FR),('v7+Dv (ref)',SETS['filter+Ah+Dv'],FK,FR),('filter only (ref)',SETS['filter'],.07,.0105)):
            for l,a,c in (('24-25',0,24),('2026 fresh',24,34),('34m',0,34)):r.append(dict(set=n,per=l,**row(b,S,k,a,c,rm=rm)))
        print(pd.DataFrame(r).drop(columns='avg_start').round(4).to_string())
        t=b.sig;z=t.ts>='2026-01-01';print(t.groupby([z,t.bad]).R.agg(['size','mean',lambda x:(x>0).mean()]).round(3).to_string())
        for q in range(4):print('filter by strategy 2026',"ACDE"[q],{('kept' if g else 'skipped'):(len(y),round((y.R>0).mean(),2),round(y.R.mean(),2),round(y.pnl.mean()*10,1)) for g,y in t[z&(t.s=="ACDE"[q])].groupby(t.bad<=1)})
        p=b.path(FS,k=FK,rmax=FR);print(b.trades(34,True).round(1).to_string());print(p.set_index('m').ret.round(3).to_dict())
        a=[(b.path(FS,k=FK,rmax=FR,i0=i,i1=min(i+12,34)),b.path(SETS['v4'],i0=i,i1=min(i+12,34))) for i in range(29)];print('29 starts: mean>=5%% v7 %d v4 %d | avg v7 %.4f v4 %.4f | min_eq %.4f worst_day %.4f'%(sum(x.ret.mean()>=.05 for x,_ in a),sum(y.ret.mean()>=.05 for _,y in a),np.mean([x.ret.mean() for x,_ in a]),np.mean([y.ret.mean() for _,y in a]),min(x.min_eq.min() for x,_ in a),min(x.worst_day.min() for x,_ in a)))
    if w=='stress':
        r=[]
        for x in (.2,.5):
            b=make(R,extra=x)
            for l,a,c in (('2026 fresh',24,34),('34m',0,34)):r+=[dict(extra=x,set=n,per=l,**row(b,S,k,a,c,rm=rm)) for n,S,k,rm in (('v4',SETS['v4'],.07,.0105),('v7',FS,FK,FR))]
        print(pd.DataFrame(r).drop(columns='avg_start').round(4).to_string())
    if w=='causal':
        F=pickle.load(open(R+'/v7.pkl','rb'));bad=n_=0
        for cut in ('2025-04-02','2026-05-06'):
            c=make(R,cut);N=len(c.M.o)
            for n in FS:
                x=F.L[F.ls==F.names.index(n)];z=c.L[c.ls==c.names.index(n)];x=x[x[:,1]<N-1500];z=z[z[:,1]<N-1500];n_+=len(x);bad+=x.shape!=z.shape or not np.allclose(x[:,:7],z[:,:7])
        print('causality mismatches',bad,'legs compared',n_)
    if w=='mc':
        b=pickle.load(open(R+'/v7.pkl','rb'));M=b.M
        for nm,S,k,rm in (('v4',SETS['v4'],.07,.0105),('v7',FS,FK,FR)):
            g=np.random.default_rng(2);mu=np.array([float(S.get(n,0)) for n in b.names]);Y=[]
            for y in range(400):
                bal=1e7;rr=[];mn=1.;wd=0.;out=0.
                for i in g.integers(0,34,12):
                    e,m_,d,_,_,_=B.acct(M.o,M.h,M.l,M.c,b.ud,b.L,b.ls,b.STm,mu,bal,1e7,k,.15,rm,0.,b.b[i],b.b[i+1],.035,.93,.021,1.15);rr.append(e/bal-1);out+=max(e-1e7,0)/1e7;bal=min(e,1e7);mn=min(mn,m_/1e7);wd=min(wd,d)
                Y.append((np.mean(rr),out,(np.array(rr)>=.04).sum(),mn,wd))
            Y=np.array(Y);print(nm,'mean %.3f P(12m>=5%%) %.2f withdrawn median %.2f 5pct %.2f months>=4%% %.1f/12 min_eq %.4f worst_day %.4f'%(Y[:,0].mean(),(Y[:,0]>=.05).mean(),np.median(Y[:,1]),np.quantile(Y[:,1],.05),Y[:,2].mean(),Y[:,3].min(),Y[:,4].min()))
