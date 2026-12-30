"""Volatility-normalised data: every day's price CHANGES are scaled by target/ATR(prior 10 days), so range size and the cost/ATR ratio are
the same in every year. Then: frozen v4/v8, and does recent performance of 786 configs persist?
usage: python normalized.py OLD NEW build | book | ideas PART | persist"""
import sys,os,glob,warnings;warnings.filterwarnings('ignore')
import engine as E,v8,pandas as pd,numpy as np
T=50.   # $/day after scaling (about the 2024-26 mean ATR)
def norm(d):
    dk=d.ts.dt.normalize().factorize()[0];g=d.groupby(dk);atr=(g.h.max()-g.l.min()).rolling(10,min_periods=5).mean().shift().bfill().to_numpy()
    f=(T/atr)[dk];c=d.c.to_numpy();pc=np.r_[d.o.iloc[0],c[:-1]];C=3000+np.cumsum((c-pc)*f);PC=np.r_[3000.,C[:-1]]
    C+=max(0,1000-C.min());PC=np.r_[C[0]-(c[0]-pc[0])*f[0],C[:-1]];r=d.copy();r['c']=C
    for k in 'ohl':r[k]=PC+(d[k].to_numpy()-pc)*f
    r['h']=r[list('ohlc')].max(axis=1);r['l']=r[list('ohlc')].min(axis=1);return r
def tst(x):x=np.asarray(x,float);return x.mean()/x.std(ddof=1)*len(x)**.5
if __name__=='__main__':
    O,N,w=sys.argv[1:4];pd.set_option('display.width',240)
    if w=='build':
        for p in (O,N):os.makedirs(p+'/norm',exist_ok=True);r=norm(pd.read_pickle(p+'/m1.pkl'));r.to_pickle(p+'/norm/m1.pkl');q=r.groupby(r.ts.dt.normalize());z=(q.h.max()-q.l.min());print(p[-4:],'median day range by year',z.groupby(z.index.year).median().round(1).to_dict(),'price',round(r.l.min()),round(r.h.max()))
    if w=='book':
        for p,st in ((O,'2019-01-01'),(N,'2024-01-01')):
            b=v8.make(p+'/norm',start=st);n=len(b.ms);M=b.M;yr=M.ts.dt.year.to_numpy()
            for nm,S,k in (('v4',v8.SETS['v4'],.07),('v8',v8.SETS['v4+HSX'],.05)):
                q=pd.concat([b.path(S,k=k,i0=i,i1=i+1) for i in range(n)]);y=q.m.str[:4];print(st[:4],nm,'monthly from 10M %.4f t %.2f pos %d/%d'%(q.ret.mean(),tst(q.ret),(q.ret>0).sum(),n),q.groupby(y).ret.mean().round(4).to_dict())
            R=[]
            for i,s in enumerate(b.names):
                L=b.L[b.ls==i];z=L[:,3]/L[:,4];yy=yr[L[:,0].astype(int)];R.append(dict(s=s,n=len(z),win=(z>0).mean(),R=z.mean(),t=tst(z),R_nocost=(z+.4/L[:,4]).mean(),**{str(u):z[yy==u].mean() for u in np.unique(yy)}))
            print(pd.DataFrame(R).round(3).to_string())
    if w=='ideas':
        import ideas as ID
        part=int(sys.argv[4])
        for p in (O,N):
            s=ID.I(E.Mkt(E.load(p+'/norm','2019-01-01','2027-01-01')));keep=[];run=s.M.run
            def rec(df,run=run,keep=keep):
                t=run(df);keep.append(t);return t
            s.M.run=rec;H=[]
            add=s.add
            def add2(fam,par,df):
                k=len(s.res);t=add(fam,par,df)
                if len(s.res)>k:
                    z=t.R.groupby(t.ts.dt.year*4+(t.ts.dt.month-1)//3).agg(['sum','size']);H.append(z.assign(fam=fam,par=str(par)).reset_index(names='q'))
                return t
            s.add=add2
            for f in ID.PARTS[part]:f(s)
            pd.concat(H).to_pickle(f'{p}/norm/q_{part}.pkl')
    if w=='persist':
        for p,nm in ((O,'2019-21'),(N,'2024-26')):
            a=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(p+'/norm/q_?.pkl'))]);a['id']=a.fam+'|'+a.par;s=a.pivot(index='id',columns='q',values='sum').fillna(0);n=a.pivot(index='id',columns='q',values='size').fillna(0);Q=list(s.columns)
            globals()['S_'+nm[:4]]=(s,n);fam=pd.Series([i.split('|')[0] for i in s.index],index=s.index)
            print('==',nm,len(s),'configs, mean R/trade all',round(s.values.sum()/n.values.sum(),3))
            for back,fw in ((2,1),(4,1),(4,2),(4,4)):
                c=[];top=[];allm=[];ft=[]
                for i in range(back,len(Q)-fw+1,fw):
                    b=Q[i-back:i];f=Q[i:i+fw];rb=s[b].sum(axis=1)/n[b].sum(axis=1).clip(lower=1);rf=s[f].sum(axis=1)/n[f].sum(axis=1).clip(lower=1);ok=(n[b].sum(axis=1)>=10)&(n[f].sum(axis=1)>=3);tb=(rb*n[b].sum(axis=1)**.5)
                    c.append(rb[ok].rank().corr(rf[ok].rank()));j=tb[ok].nlargest(20).index;top.append(s.loc[j,f].values.sum()/n.loc[j,f].values.sum());allm.append(s.loc[ok,f].values.sum()/n.loc[ok,f].values.sum())
                    fb=tb[ok].groupby(fam[ok]).median();k=fam.index[fam.isin(fb.nlargest(5).index)];ft.append(s.loc[k,f].values.sum()/n.loc[k,f].values.sum())
                print(f'past {back}q -> next {fw}q: rank corr mean {np.mean(c):+.2f} (min {min(c):+.2f} max {max(c):+.2f}, positive {sum(x>0 for x in c)}/{len(c)}) | next R/trade: top20 configs {np.mean(top):+.3f} (positive {sum(x>0 for x in top)}/{len(top)}) top5 families {np.mean(ft):+.3f} ({sum(x>0 for x in ft)}/{len(ft)}) all {np.mean(allm):+.3f}')
        a,b=S_2019,S_2024;ra=(a[0].sum(axis=1)/a[1].sum(axis=1));rb=(b[0].sum(axis=1)/b[1].sum(axis=1));print('between periods, normalised: rank corr %.2f'%ra.rank().corr(rb.reindex(ra.index).rank()))
        # same-length comparison: 12 months vs a different 12 months, inside one period and across the two
        def yr(z,k):return z[0].iloc[:,k:k+4].sum(axis=1)/z[1].iloc[:,k:k+4].sum(axis=1).clip(lower=1)
        Y={'2019':yr(a,0),'2020':yr(a,4),'2021':yr(a,8),'2024':yr(b,0),'2025':yr(b,4),'2026':yr(b,8)};print(pd.DataFrame(Y).rank().corr().round(2).to_string())
