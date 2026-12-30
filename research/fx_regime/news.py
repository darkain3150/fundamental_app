"""Own: after a scheduled release the first 5 minutes show how surprising it was. Does the rest arrive later? Traded at currency level: the home currency against the strongest opposite / weakest partner among cheap pairs.
wrong = price back at the pre-release level (follow) or 1x further (fade). Out there, or at the time the reason expires. Control: same clock and days without a jump, coin side."""
from bk import *
EV={'US 8:30':('NM',510,'USD'),'US 10:00':('NM',600,'USD'),'US 14:00 Fed':('NM',840,'USD'),'Canada 8:30':('NM',510,'CAD'),'UK 7:00':('LM',420,'GBP'),'UK 12:00 BoE':('LM',720,'GBP'),'Euro 10:00':('LM',600,'EUR'),'ECB 13:15':('LM',795,'EUR'),'Swiss 7:30':('LM',450,'CHF'),'Japan 8:50':('TM',530,'JPY'),'Japan midday BoJ':('TM',690,'JPY'),'Australia data':('TM',570,'AUD'),'Australia RBA':('TM',690,'AUD'),'NZ data':('TM',405,'NZD'),'NZ RBNZ':('TM',600,'NZD'),'Tokyo CPI for yen':('TM',510,'JPY')}
o8=lo8;c8=lc;rows={};rng=np.random.default_rng(0);ck=dict(NM=NM,LM=LM,TM=TM)
@njit(cache=True)
def hold(q,p,d,pre,fade,mx,o,h,l,at,sp,sl,nite,di,RD,mk):
    n=len(q);R=np.full(n,np.nan)
    for i in range(n):
        k=p[i];D=d[i];b=q[i];a=at[b,k];off=0. if D>0 else sp[k];e=o[b,k]+(sp[k] if D>0 else 0.)+D*sl[k];mv=abs(o[b,k]-pre[i]);st=pre[i]+off if not fade else o[b,k]-D*1.*mv+off;ac=0.;st=st if D*(e-st)>.1*a else e-D*.1*a
        tg=pre[i]+off if fade else e+D*1e9
        for j in range(b,min(b+mx,len(o)-1)+1):
            O=o[j,k]+off;x=np.nan
            if j>b and nite[j]>0:ac-=nite[j]*(mk-D*RD[di[j],k])/365*e/a
            if j-b>=mx or j==len(o)-1:x=O-D*sl[k]
            elif D*((l[j,k] if D>0 else h[j,k])+off-st)<=0:x=(min(O,st) if D>0 else max(O,st))-D*sl[k]
            elif D*((h[j,k] if D>0 else l[j,k])+off-tg)>=0:x=tg
            if not np.isnan(x):R[i]=D*(x-e)/a+ac;break
    return R
yes=lambda q:np.where((q>=272)[:,None],lc[np.maximum(q-1,0)]-lc[np.maximum(q-272,0)],0)
for nm,(z,t0,cur_) in EV.items():
    x=ck[z];b=np.flatnonzero(x==t0);b=b[(b>600)&(b<N-900)&(ddow[di[b]]<5)];k=CC.index(cur_);mv=(c8[b]-o8[b])[:,k];nr=pd.Series(np.abs(mv)).rolling(60,min_periods=10).median().shift().to_numpy();ok=~np.isnan(nr)
    for big in(2.,4.):
        J=b[ok&(np.abs(mv)>big*nr)];m0=mv[ok&(np.abs(mv)>big*nr)]
        if len(J)<3:continue
        P1=[];
        for j,m_ in zip(J,m0):
            r_=(c8[j]-o8[j])*np.sign(m_);cand=[q for q in range(28) if k in(B1[q],B2[q]) and costA[q]<.1];oth=[B2[q] if B1[q]==k else B1[q] for q in cand];y=int(np.argmin([r_[u] for u in oth]));P1.append((cand[y],(1 if B1[cand[y]]==k else -1)*int(np.sign(m_))))
        p=np.array([u[0] for u in P1]);d=np.array([u[1] for u in P1]);pre=M.o[J,p]
        prior=np.sign(yes(J)[:,k])*np.sign(m0)
        for wait in(1,3,12):
            q=J+wait;still=np.sign((M.o[q,p]-pre)*d)>0
            for fl,sel in(('all',still),('with yesterday',still&(prior>0)),('against yesterday',still&(prior<0))):
                for fade in(0,1):
                    for hn,mx in(('1h',12),('4h',48),('1 day',272),('3 days',816)):
                        if sel.sum()<3:continue
                        R=hold(q[sel],p[sel],d[sel]*(1-2*fade),pre[sel],bool(fade),mx,M.o,M.h,M.l,AT5,M.sp,M.sl,NT,di,RD,MK);rows[nm,big,wait,fl,fade,hn]=(R,R*AT5[q[sel],p[sel]]/PIP[p[sel]],lv.wkid[q[sel]])
if __name__=="__main__":pd.to_pickle(rows,S+'/news.pkl');print(YEAR,len(rows))
