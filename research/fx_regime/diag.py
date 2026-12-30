"""Where do the frozen candidate's trades win, lose and leak? Feature-of-entry breakdown + path (MFE/MAE) + what happened after the exit."""
from port import *
M,F,E,X=ctx();s=sig(M,F,E,X,'unwind',1.8,'none','dip','more');m,l=run(M,[s],[MG['tight']]);q0,q1=l[:,0].astype(int),l[:,1].astype(int);p=(l[:,2]%28).astype(int);D=l[:,3];ep=l[:,7]
hi=np.searchsorted(M.HT,M.t[q0].floor('h'))-1;at=M.AT[hi,p];J=np.array(['JPY' in PAIRS[i] for i in p])
d=pd.DataFrame(dict(D=D,p=p,J=J,pips=l[:,4]/M.pip[p],a=l[:,4]/at,R=l[:,4]/l[:,6],hrs=(q1-q0)/12,m=M.t[q0].month,hour=M.t[q0].hour,cost=(M.sp[p]+2*M.sl[p])/at))
sp=M.sp[p];mfe=[];mae=[];aft={24:[],72:[]}
for i in range(len(l)):
    a,b=q0[i],q1[i]+1;h,lo=M.h[a:b,p[i]],M.l[a:b,p[i]];mfe.append(((h.max()-ep[i]) if D[i]>0 else (ep[i]-lo.min()-sp[i]))/at[i]);mae.append(((lo.min()-ep[i]) if D[i]>0 else (ep[i]-h.max()-sp[i]))/at[i])
    for H in aft:aft[H].append(D[i]*(M.c[min(q1[i]+12*H,len(M.c)-1),p[i]]-M.c[q1[i],p[i]])/at[i])
d['mfe'],d['mae'],d['aft24'],d['aft72']=mfe,mae,aft[24],aft[72]
# unit order inside a pyramid
d['q0']=q0;d['pos']=0
for k,g in d.assign(k=l[:,2]).groupby(['k',l[:,1]]):
    d.loc[g.sort_values('q0').index,'pos']=np.arange(1,len(g)+1)
d['size']=d.groupby([l[:,2],l[:,1]])['pos'].transform('max')
def T(k,nm):
    k=pd.Series(np.asarray(k),index=d.index,name="key") if not isinstance(k,pd.Series) else k.rename("key")
    g=d.groupby(k,observed=True);w=g.apply(lambda x:pd.Series(dict(n=len(x),win=100*(x.pips>0).mean(),W=x.pips[x.pips>0].mean(),L=x.pips[x.pips<=0].mean(),avg=x.pips.mean(),atr=x.a.mean(),R=x.R.mean(),nonJ=x.a[~x.J].mean(),mfe=x.mfe.mean(),aft24=x.aft24.mean(),aft72=x.aft72.mean())));print('\n'+nm);print(w.round(2).to_string())
T(d.J,'JPY?');T(pd.cut(d.hrs,[-1,2,6,12,24,48,200]),'holding hours');T(d.pos,'pyramid unit no.');T(d['size'],'units reached');T(pd.cut(d.hour,[-1,5,9,14,18,24]),'entry server hour');T(pd.qcut(d.cost,4),'cost/ATR')
for f in('gap480','gap72','gap24','gap120','idx3','chan_pos48','chan_slope48','chan_slope120','dist_ma21','dist_ma55','level120','rsi14','smooth480','ribbon_h1'):
    if f in F:T(pd.qcut(D*np.nan_to_num(F[f][hi,p]),3,duplicates='drop'),f+' (in trade direction)')
for f in('range120','range24','disp72','ribbon_width','compress'):T(pd.qcut(np.nan_to_num(E[f][hi,p]),3),f)
print('\nlosers: MFE quantiles (ATR)',d.mfe[d.pips<=0].quantile([.25,.5,.75,.9]).round(2).tolist(),'share of losers that were >=0.5 ATR up',(d.mfe[d.pips<=0]>=.5).mean().round(2));print('winners: realised/MFE',(d.a[d.pips>0]/d.mfe[d.pips>0]).median().round(2),'MFE med',d.mfe[d.pips>0].median().round(2))
