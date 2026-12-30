"""v2 unwind + failed-thrust book, one account, shared limits. Book 2 = 12 neighbouring settings vote (no single tuned point)."""
import sys;from ens import *
JP=J
def ft(minv=.5,dips=(.2,.3,.4),wicks=(.3,.35,.4,.5),last=9,body=True):
    d=M.HT.normalize();u,di=np.unique(np.asarray(d),return_inverse=True);n=len(u);H=M.H;hr=np.asarray(M.HT.hour);dw=np.asarray(pd.DatetimeIndex(u).dayofweek);g=lambda x,f:getattr(pd.DataFrame(x).groupby(di),f)().to_numpy()
    O,Hh,L,C_=g(H['o'],'first'),g(H['h'],'max'),g(H['l'],'min'),g(H['c'],'last');A=pd.DataFrame(M.AT).groupby(di).first().to_numpy();rg=np.maximum(Hh-L,1e-9);up=(np.minimum(O,C_)-L)/rg;dn=(Hh-np.maximum(O,C_))/rg;b=C_-O;wd=np.flatnonzero(dw<5);prev=np.full(n,-1);prev[wd[1:]]=wd[:-1]
    ok=hr>=1;op=np.full((n,28),np.nan)
    for k in range(n):
        i=np.flatnonzero((di==k)&ok);op[k]=H['o'][i[0]] if len(i) else np.nan
    lo=pd.DataFrame(np.where(ok[:,None],H['l'],np.nan)).groupby(di).cummin().to_numpy();hi=pd.DataFrame(np.where(ok[:,None],H['h'],np.nan)).groupby(di).cummax().to_numpy();V=np.zeros(H['c'].shape)
    for w in wicks:
        z=np.where((up>w)&((b>0)|(not body)),1,np.where((dn>w)&((b<0)|(not body)),-1,0));y=np.where((prev>=0)[:,None],z[np.maximum(prev,0)],0)[di]
        for q in dips:
            hit=np.where(y>0,lo<=op[di]-q*A[di],np.where(y<0,hi>=op[di]+q*A[di],False))&(y!=0);fh=np.full((n,28),99)          # hour of first trigger; must be by hour `last`
            for h in range(1,last+1):
                r=np.flatnonzero(hr==h);fh[di[r]]=np.where(hit[r]&(fh[di[r]]==99),h,fh[di[r]])
            V+=np.where((fh[di]<=hr[:,None])&(hr[:,None]<21),-y,0)
    V/=len(dips)*len(wicks);a=np.abs(V);return np.where(a>=minv,np.sign(V),0),np.full(V.shape,1.5),np.clip(.5+a,.5,1.5)
U=[.75,1.5,.5,1,0,0,0,120,1.,12]
def F_(w,stop=.5,trail=0.):return [stop,trail,99,1,0,0,1,0,w,24]
def uw(hrs=range(0,14)):
    from abl import HS
    HS['x']=hrs;Vv=sum(sig2(M,F,E,X,t,c,d,9.,'x','flat')[0] for t,c,d in NB)/27;a=np.abs(Vv);return np.where(a>=.5,np.sign(Vv),0),np.abs(X),np.clip(.5+a,.5,1.5)
def go3(s,c,risk=.01,**k):return run(M,s,c,k=risk*4.76,rmax=risk,**k)
if __name__=='__main__':
    f=ft();u=uw();u2=uw(range(0,11));u3=uw(range(0,9))
    for n,s,c in(('v2 unwind',[u],[U]),('unwind entries <11:00',[u2],[U]),('unwind entries <09:00',[u3],[U])):show(n,*go3(s,c))
    for st_ in(.35,.5,.75):show(f'FT alone 1% stop{st_}',*go3([f],[F_(1.,st_)]))
    show('FT alone .4%',*go3([f],[F_(.4)]));show('FT nonJPY',*go3([f],[F_(1.)],only=~J));show('FT dips lower-wick no body',*go3([ft(body=False)],[F_(1.)]))
    for nm,uu in(('v2',u),('<11h',u2)):
        for w in(.3,.5,.8):show(f'{nm} + FT w{w}',*go3([uu,f],[U,F_(w)]))
    r=[go3([x],[c])[0].ret.to_numpy() for x,c in((u,U),(f,F_(1.)))];print('month corr',np.corrcoef(r)[0,1].round(2))
