"""What does currency strength predict? Gross forward moves (no management, no cost) in pips and daily ranges. 2024-25 only.
usage: python signal_study.py OUT_DIR"""
import sys,numpy as np,pandas as pd,data,strat,costs as C
M=data.Mkt(sys.argv[1]+'/panel.npz',end='2026-01-01');G=strat.Sig(M);lc=G.lc;px=M.H['c'];yr=M.HT.year.to_numpy();hr=M.HT.hour.to_numpy();pd.set_option('display.width',220)
cost=np.array([C.SPREAD[p]+2*C.SLIP for p in M.P])
def fwd(H):
    f=np.full_like(px,np.nan);f[:-H]=(px[H:]-px[:-H]);return f
def stat(D,H,step=None):
    """non-overlapping-ish sampling every `step` hours; t uses the mean over all pairs at one time as one observation"""
    f=fwd(H);step=step or H;o=[]
    I=np.arange(620,len(px)-H,step);d=D[I];x=d*f[I]/M.pip;a=d*f[I]/M.AT[I];n=(d!=0).sum(1);k=n>0;cs=(np.abs(d)*cost).sum(1)
    P=x[k].sum(1)/n[k];A=a[k].sum(1)/n[k];y=yr[I][k]
    return dict(obs=int(n.sum()),pips=np.nansum(x)/n.sum(),cost=cs.sum()/n.sum(),atr=np.nanmean(A),t=np.nanmean(A)/np.nanstd(A)*k.sum()**.5,a24=np.nanmean(A[y==2024]),a25=np.nanmean(A[y==2025]))
r=[]
for L in (6,24,48,72,120,240,480):
    for n in (1,2,3):
        D,_=G.dirs(L,n,'none',4)
        for H in (4,24,72,120,240):r.append(dict(L=f'{L/24:g}d',n=n,H=H,**stat(D,H)))
r=pd.DataFrame(r);print(r.pivot_table(index=['L','n'],columns='H',values='t',sort=False).round(2).to_string());print(r.pivot_table(index=['L','n'],columns='H',values='pips',sort=False).round(1).to_string())
print('mid-term direction, split by what short-term strength is doing')
q=[]
for Lm in (120,240,480):
    for n in (1,2,3):
        D,_=G.dirs(Lm,n,'none',4)
        for Ls in (6,24,48):
            s=G.strength(Ls);ds=np.sign(np.nan_to_num(s[:,M.b1]-s[:,M.b2]));z=np.abs(s[:,M.b1]-s[:,M.b2])
            for nm,k in (('agree',ds==D),('pullback',ds==-D),('deep pullback',(ds==-D)&(z>.5))):
                for H in (24,72,120):q.append(dict(Lm=Lm//24,n=n,Ls=Ls,state=nm,H=H,**stat(np.where(k,D,0),H)))
q=pd.DataFrame(q);print(q.pivot_table(index=['Lm','n','Ls'],columns=['state','H'],values='t',sort=False).round(1).to_string());print(q.sort_values('t',ascending=False).head(12).round(3).to_string())
print('trend filter on the mid direction (H=72)');z=[]
for Lm in (120,240,480):
    for n in (1,2):
        for tf in (1,4,24):
            for f in ('none','ma','adx','both','pull'):D,_=G.dirs(Lm,n,f,tf);z.append(dict(Lm=Lm//24,n=n,tf=tf,f=f,**stat(D,72)))
z=pd.DataFrame(z);print(z.pivot_table(index=['Lm','n','tf'],columns='f',values='t',sort=False).round(2).to_string());print(z.pivot_table(index=['Lm','n','tf'],columns='f',values='pips',sort=False).round(1).to_string())
