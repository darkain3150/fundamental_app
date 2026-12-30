"""Is the US 8:30 give-back real? Neighbouring settings, and the same rule at clocks without a release."""
from news import hold,yes,o8,c8;from bk import *
k=CC.index('USD');out=[]
def test(t0,big,wait,mx,filt=True,mode='against'):
    b=np.flatnonzero(NM==t0);b=b[(b>600)&(b<N-900)&(ddow[di[b]]<5)];mv=(c8[b]-o8[b])[:,k];nr=pd.Series(np.abs(mv)).rolling(60,min_periods=10).median().shift().to_numpy();g=np.abs(mv)>big*nr;J,m0=b[g],mv[g];pr=np.sign(yes(J)[:,k])*np.sign(m0);g=pr<0 if mode=='against' else pr>0 if mode=='with' else pr==pr;J,m0=J[g],m0[g];R=[]
    for p in range(28):
        if k not in(B1[p],B2[p]) or costA[p]>=.1:continue
        d=(1 if B1[p]==k else -1)*np.sign(m0).astype(int);q=J+wait;pre=M.o[J,p];s=(M.o[q,p]-pre)*d>0
        if s.sum():R.append(pd.Series(hold(q[s],np.full(s.sum(),p),-d[s],pre[s],True,mx,M.o,M.h,M.l,AT5,M.sp,M.sl,NT,di,RD,MK),q[s]))
    if not R:return np.zeros(0)
    return pd.concat(R).groupby(level=0).mean().to_numpy()       # one number per event: average of all USD pairs
r={}
for mode in('against','with','any'):
    for big in(2,3,4,6):
        for wait in(6,12,24):
            for mx in(48,272,816):r['8:30',mode,big,wait,mx]=test(510,big,wait,mx,mode=mode)
for t0 in range(420,900,30):
    if t0!=510:r[f'{t0//60}:{t0%60:02d}','against',3,12,272]=test(t0,3,12,272)
pd.to_pickle(r,S+'/news2.pkl')
