"""61巡目: 数時間の抜け(形C)。決めごとは TICK_RESULTS.md"""
import glob,numpy as np,pandas as pd,rb_sig as g,r59,r60
from numba import njit
R=g.R;OLD=r60.OLD;LN=(36,72,144)
SEG=(('選1','2024-07-01','2025-07-01'),('選2','2026-01-01','2026-08-01'),('確1','2025-07-01','2026-01-01'),('確2','2026-08-01','2026-12-01'),('最後','2023-01-31','2024-07-01'),('全','2023-01-31','2026-12-01'))
@njit
def brk(x,n):
    o=np.zeros(len(x));s=0.
    for i in range(n,len(x)):
        hi=x[i-n:i].max();lo=x[i-n:i].min();v=x[i];mid=(hi+lo)/2
        if s>0 and v<mid or s<0 and v>mid: s=0.
        if v>hi: s=1.
        elif v<lo: s=-1.
        o[i]=s
    return o
def sig(F,N,late=0): u=np.mean([brk(F.mc.values.astype(float),n) for n in LN],0);u=np.r_[np.zeros(1+late),u[:-1-late]];return np.where(N>0,u/np.where(N>0,N,1),0.)   # 終わった足の合図を次の足で
def one(F,ms,w,st,dff,a,b,cost=200.):
    i=(ms>=pd.Timestamp(a).value//10**6)&(ms<pd.Timestamp(b).value//10**6);nt,rt,_=r59.nights(ms[i],dff);assert np.isfinite(rt).all();O,C=[F[k].values[i].astype(float) for k in('bo','bc')];fin=np.r_[0,(C*rt)[:-1]]*nt/36500
    return r60.daily(r60.run(w[i].astype(float),O,C,st[i],np.full(i.sum(),cost),fin),ms[i])
sh=lambda y:round(float(y.mean()/y.std()*252**.5),2)
def load(which):
    if which=='now':
        F=pd.concat(list(map(g.scan,g.FILES))).sort_values('k').reset_index(drop=True);z=np.load(R+'rb_sig.npz');return F,z['ms'],z['w'],z['st']
    r59.N_=OLD if which=='old' else R+'new/';F=r59.bars('20[12]*' if which=='old' else '2[12]');F,ms,a,b,st,Z=g.build(False,F,sorted(glob.glob(OLD+'j20*.csv' if which=='old' else R+'new/j2[12].csv')),r60.ev_old().t);return F,ms,(a+b)/Z[5],st
def rates(): d=pd.concat([pd.read_csv(p,index_col=0,parse_dates=True).iloc[:,0] for p in(OLD+'dff.csv',R+'new/dff21.csv',R+'ext/DFF.csv')]);return d[~d.index.duplicated(keep='last')].sort_index()
if __name__=='__main__':
    dff=rates();F,ms,w,st=load('now');N=r60.width(F);c=sig(F,N);T=lambda x,cost=200.:{k:sh(one(F,ms,x,st,dff,a,b,cost)) for k,a,b in SEG}
    sd=lambda x:pd.concat([one(F,ms,x,st,dff,a,b) for _,a,b in SEG[:2]]).std();t0=T(w);tc=T(c);tl=T(sig(F,N,1));W=w/sd(w)+.5*c/sd(c);t=T(W);y=one(F,ms,c,st,dff,*SEG[-1][1:]);yw=one(F,ms,w,st,dff,*SEG[-1][1:])
    print('今の組',t0,'\n形C',tc,'費用0',T(c,0.),'\n  5分遅れ',tl,'\n  組との相関',round(float(y.corr(yw)),2),'向きの変わった回数/月',round(float((np.diff(np.sign(c))!=0).sum()/47),1),'\n組+形C',t)
    r60.show('形Cの内訳',F,ms,{'形C':c},st,N,dff,'2023-01-31','2026-12-01',0.,True)
    ok1=tc['選1']>0 and tc['選2']>0 and tc['全']>=.7;ok2=all(t[k]>t0[k] for k in('選1','選2','全')) and sum(t[k]>t0[k] for k in('確1','確2','最後'))>=2;ok4=tl['選1']>0 and tl['選2']>0 and tl['全']>=.7
    F,ms,w,st=load('22');N=r60.width(F);c=sig(F,N);r60.show('2021〜22年',F,ms,{'形C':c},st,N,dff,'2021-10-01','2023-01-01',0.)
    F,ms,w,st=load('old');N=r60.width(F);c=sig(F,N);r60.show('以前',F,ms,{'形C':c},st,N,dff,'2015-04-01','2021-07-01',0.,True);y=one(F,ms,c,st,dff,'2015-04-01','2021-07-01',0.);ny=(y.groupby(y.index.year).sum()>0).sum();ok3=sh(y)>=.5 and ny>=5
    print('条件①〜④',ok1,ok2,ok3,ok4,'★' if ok1 and ok2 and ok3 and ok4 else '');print('終了')
