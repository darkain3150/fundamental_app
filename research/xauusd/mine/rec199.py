"""202巡目の付録: 199(FOMC)・200(雇用統計とCPI)を、金だけ・直近の期間で動かす。式は fomc199.py・data200.py のまま、会合と公表日だけ2025年まで延ばす。使い方: rec199.py mat | (なし)"""
import sys,os,re
ARG=sys.argv[1:];sys.argv=sys.argv[:1];sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import recent as rc,numpy as np,pandas as pd,fomc199 as f,season176 as q
from concurrent.futures import ProcessPoolExecutor
D=pd.Timestamp;RG=rc.RG;END=D('2026-01-01')
def meets():
    o=list(f.meets()[lambda m:m<D(2021,1,1)]) if False else [x for x in f.meets() if x<D(2021,1,1)];x=f.txt(f.R+'probe/fomc.html')
    for y in range(2021,2026):
        b=x[x.index(f'{y} FOMC Meetings')+10:];b=b[:b.index('FOMC Meetings')] if 'FOMC Meetings' in b else b
        o+=[D(y,f.MS[m.split('/')[-1][:3]],int(c)) for m,a,c in re.findall(r'\b([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d+)-(\d+)\*? Statement',b) if m.split('/')[-1][:3] in f.MS]
    return pd.DatetimeIndex(sorted(set(o)))
def days(s):
    d=pd.DatetimeIndex(sorted(set(re.findall(r'20(?:0[5-9]|1\d|2[0-5])-\d\d-\d\d',open(f.R+f'probe/alf_{s}.html').read()))));return pd.DatetimeIndex(pd.Series(d).groupby([d.year,d.month]).last().values)
def events():
    z=f.zs();i=z.index;M=meets();N,C=days('PAYEMS'),days('CPIAUCSL');P=[(i[a+1],float(z.iloc[a])) for a in i.get_indexer(M) if a>=0 and z.iloc[a]!=0];near=np.zeros(len(z),bool)
    for X,w in((M,3),(N,1),(C,1)):
        for a in i.searchsorted(X): near[max(a-w,0):a+w+1]=True
    g=lambda X:[(i[a+1],float(z.iloc[a])) for a in i.get_indexer(X) if a>=0 and i[a] not in M and z.iloc[a]!=0];O=[(i[a+1],float(z.iloc[a])) for a in np.flatnonzero(~near[:-1]) if z.iloc[a]!=0 and i[a]<END]
    return M,N,C,dict(FOMC=P,雇用とCPI=sorted(set(g(N)+g(C))),雇用=g(N),CPI=g(C),ほか=O)
def side(S):
    g=rc.G(S+'.npz');g.live=(g.N>0)&~g.st.astype(bool);s=type('S',(),{})();s.g=g;s.T=[q.Side.mk(s,g.ms,g.b,np.log(g.O),np.where(g.N>0,g.N/g.O,np.nan),.0086*np.nan_to_num(g.N/g.O),g.live,np.nan_to_num(g.fin/g.O),0*g.O)];s.ud=pd.DatetimeIndex(q.E0+pd.to_timedelta(np.unique(g.day),unit='D'));return s
def unit(a):
    n,S,E,sh=a;s=side(S);o={}
    for w in sh:
        R=[];Y=[]
        for d,z in E:
            v=[f.r.gold(s,d,h,-z,w) for h in(5,20)]
            if any(x is None for x in v): continue
            y=pd.concat(v).groupby(level=0).sum()/2;Y.append(y);R.append((d,z,y.sum()))
        o[w]=(R,(pd.concat(Y).groupby(level=0).sum() if Y else pd.Series(dtype=float)).reindex(s.ud).fillna(0.).values if w==0 else None)
    return (n,S),o
if __name__=='__main__':
    M,N,C,X=events();c=lambda v,S:sum(D(RG[S][1])<=d<D(RG[S][2]) for d,_ in v)
    print('会合/年',pd.Series(M.year).value_counts().sort_index().loc[2018:].to_dict(),'雇用',pd.Series(N.year).value_counts().sort_index().loc[2021:].to_dict(),'CPI',pd.Series(C.year).value_counts().sort_index().loc[2021:].to_dict(),'両側の回数',{k:[c(v,S) for S in'AB'] for k,v in X.items()})
    if 'mat' in ARG: sys.exit()
    SH=[k for k in range(-60,61,5) if k];J=[(n,S,v,[0]+(SH if n in('FOMC','雇用とCPI') else [])) for n,v in X.items() for S in'AB']
    with ProcessPoolExecutor(2) as Q: R=dict(Q.map(unit,J))
    G=[rc.G(S+'.npz') for S in'AB'];r=lambda v:[round(float(x),3) for x in v]
    for n in X:
        o=[R[n,S] for S in'AB'];e=[np.array([x[2] for x in t[0][0]]) for t in o];al=np.concatenate(e);v=[x.mean() for x in e];y=[t[0][1] for t in o];gn=[G[k].gain(y[k],(G[1-k].c[G[1-k].wk].std(),y[1-k][G[1-k].wk].std())) for k in(0,1)]
        W=[[np.mean([x[2] for x in t[w][0]]) for t in o] for w in SH] if SH[0] in o[0] else [];print(n,'回数',[len(x) for x in e],'1回N後',r(v),'÷誤差',round(al.mean()/(al.std(ddof=1)/len(al)**.5),2),'位置',r(np.mean([[a<b for a,b in zip(w,v)] for w in W],0)*100) if W else '','候補2への差',r(gn),'買・売の1回',r([x[np.array([z[1] for z in t[0][0]])*g<0].mean() for x,t in zip(e,o) for g in(1,-1)]),flush=True)
