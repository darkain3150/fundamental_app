"""124巡目: 新しい外部の材料を選ばずに測る。決めごとは TICK_RESULTS.md"""
import os,sys,io,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE));import cells,rb_sig as g
from score import Box
M=rb_path.M;C=.0086;R=os.environ['XAU_WORK']+'/ext124/'
LAG=dict(USEPUINDXD=5,T10Y2Y=3,T10Y3M=3,DGS30=3,T5YIFR=3,WALCL=5,RRPONTSYD=5,WTREGEN=5,DEXINUS=7,DEXSZUS=7,DEXUSUK=7,DEXCAUS=7,DEXUSNZ=7,NASDAQCOM=2)
LOG={'USEPUINDXD','WALCL','WTREGEN','DEXINUS','DEXSZUS','DEXUSUK','DEXCAUS','DEXUSNZ','NASDAQCOM','GPR'}
def raw():
    P={}
    for n in LAG: x=pd.read_csv(R+n+'.csv');P[n]=pd.Series(pd.to_numeric(x.iloc[:,1],errors='coerce').values,index=pd.to_datetime(x.iloc[:,0])).dropna()
    x=pd.read_csv(R+'jgb_all.csv',skiprows=1);d=pd.to_datetime(x['Date'],format='%Y/%m/%d',errors='coerce');P['JGB10']=pd.Series(pd.to_numeric(x['10Y'],errors='coerce').values,index=d)[lambda s:s.index.notna()].dropna()
    x=pd.read_excel(R+'gpr.xls');P['GPR']=pd.Series(pd.to_numeric(x['GPRD'],errors='coerce').values,index=pd.to_datetime(x['date'])).dropna();return P
def sig(P):
    day=pd.bdate_range('2011-01-03','2027-01-01');S={}
    for n,s in P.items():
        s=s.sort_index();s=s[~s.index.duplicated(keep='last')]
        if n in('USEPUINDXD','GPR'): s=s.rolling('7D').mean()                 # 曜日の癖を除く。1週間の平均
        if n in LOG: s=np.log(s.where(s>0)).dropna()
        v=s.reindex(s.index.union(day)).ffill(limit=10).reindex(day);d=v.diff(20);a=(d/(d**2).rolling(250,min_periods=200).mean()**.5).clip(-2,2)/2;r=v.rolling(750,min_periods=500).rank(pct=True)*2-1
        k=LAG.get(n,3 if n=='JGB10' else 7)
        for nm,z in(('変化',a),('高さ',r)): z=z.copy();z.index=z.index+pd.offsets.BusinessDay(k);S[n,nm]=z.dropna()
    return S
def rows(B,S):
    """形ごとの日ごとの損益(費用の前、そのまま)と費用、持ち高"""
    q=g.ny(B.ms);q=pd.DatetimeIndex(q.tz_localize(None) if q.tz is not None else q);d=(q+pd.Timedelta('6h')).normalize().values;new=np.r_[True,d[1:]!=d[:-1]];id_=np.cumsum(new)-1;f=np.flatnonzero(new);G=[];K=[];W=[]
    for z in S.values():
        i=np.searchsorted(z.index.values,d[f],side='right')-1;v=np.where((i>=0)&(d[f]-z.index.values[np.maximum(i,0)]<=np.timedelta64(10,'D')),z.values[np.maximum(i,0)],0.);n=B.N[f];w=np.where(n>0,v/np.where(n>0,n,1),0.)[id_];w=np.where(B.N>0,w,0.)
        a=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,a,k);G.append(a);K.append(k);W.append(w)
    return np.array(G),np.array(K),np.array(W)
sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5
def stat(Y,D):
    z=np.array([sr(Y[:,d]) for d in D]);return np.mean([(z[a]*z[c]).mean() for a,c in((0,1),(0,2),(1,2))]),z
def run(S,show=True):
    B=Box(M+'lex3_tmp.npz');G,K,W=rows(B,S);D=[np.flatnonzero(B.wk&(B.db==i)) for i in range(3)]
    b=np.zeros((1,B.nd));kk=np.zeros(B.nd);a=np.zeros(B.nd);L=np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.);cells.parts(L,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,0.,a,kk)    # ずっと買い(費用の前)
    E=np.zeros((len(G),B.nd));cnt=np.bincount(B.di,minlength=B.nd)
    for j in range(len(G)): E[j]=np.bincount(B.di,W[j]*B.N,minlength=B.nd)/cnt                     # その日に持った量
    X=G.copy()
    for d in D: X[:,d]-=E[:,d]*a[d].mean()
    t,z=stat(X,D);rng=np.random.default_rng(124);U=np.array([stat(X*rng.choice([-1.,1.],B.nd),D)[0] for _ in range(1000)]);print('形',len(G),'残り方',round(t,3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<t).mean()*100,1))
    if show:
        for i,n in enumerate(S): print(n[0],n[1],z[:,i].round(2),'持った量',np.abs(E[i]).mean().round(2))
    o=[]
    for h in range(3):
        u=[x for x in range(3) if x!=h];s=np.sign(z[u].sum(0));d=D[h];y=(s[:,None]*G[:,d]-K[:,d]).mean(0);o.append((round(float(sr((s[:,None]*X[:,d]).mean(0))),2),round(float(sr(y)),2)))
    print('他の2期間が決めた向きの平均: (上げ下げを引いた費用前, 費用後)',o);return t,z
if __name__=='__main__':
    P=raw()
    for n,s in P.items(): print(n,len(s),s.index.min().date(),s.index.max().date(),'最大の空き',int(s.index[s.index>='2014'].to_series().diff().dt.days.max()),'日')
    run(sig(P))
