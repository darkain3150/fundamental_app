"""200巡目: 雇用統計とCPIの日に2年金利が動いた向きへ。決めごとは ../xauusd/TICK_RESULTS.md。使い方: data200.py mat | (なし)"""
import sys,re
ARG=sys.argv[1:];sys.argv=sys.argv[:1];import fomc199 as f,numpy as np,pandas as pd,season176 as q,fx;D=f.D
def days(s):
    d=pd.DatetimeIndex(sorted(set(re.findall(r'20(?:0[5-9]|1\d|2[01])-\d\d-\d\d',open(f.R+f'probe/alf_{s}.html').read()))));return pd.DatetimeIndex(pd.Series(d).groupby([d.year,d.month]).last().values)
def events():
    z=f.zs();M=f.meets();N=days('PAYEMS');C=days('CPIAUCSL');i=z.index;end=D(2021,7,1);near=np.zeros(len(z),bool)
    for X in(M,N,C):
        for a in i.searchsorted(X): near[max(a-1,0):a+2]=True
    g=lambda X:[(i[a+1],float(z.iloc[a])) for a in i.get_indexer(X) if a>=0 and i[a] not in M and z.iloc[a]!=0 and i[a]<end];O=[(i[a+1],float(z.iloc[a])) for a in np.flatnonzero(~near[:-1]) if z.iloc[a]!=0 and i[a]<end];n,c=g(N),g(C);return n,c,sorted(set(n+c)),O,f.events()[2]
if __name__=='__main__':
    n,c,E,O,F=events()
    if 'mat' in ARG:
        for w,(a,b) in dict(A=(D(2006,2,1),D(2015,1,1)),B=(D(2015,4,1),D(2021,7,1))).items(): print(w,[(k,len(v),round(np.mean(v),2)) for k,X in(('雇用',n),('CPI',c),('両方',E),('ほか',O)) for v in[[abs(s) for d,s in X if a<=d<b]]])
        sys.exit()
    SH=[k for k in range(-60,61,5) if k];J=[(nm,S,E,SH[i::2]) for nm in('金','ドル') for S in'AB' for i in(0,1)]+[(nm,S,X,[0]) for nm in('金','ドル') for X in(E,n,c,O,sorted(F+E)) for S in'AB'];L=J
    with f.ProcessPoolExecutor(3) as Q: X=list(Q.map(f.unit,J))
    Ss={s:q.Side(s,fx.Box(s)).g for s in'AB'};G=[Ss['A'],Ss['B']];r=lambda v:[round(float(x),3) for x in v];k=8
    for nm in('金','ドル'):
        sh={S:{} for S in'AB'};[sh[a[1]].update(o) for a,o in X[:8] if a[0]==nm];W=np.array([min(np.mean([x[2] for x in sh[S][w][0]]) for S in'AB') for w in SH])
        for lab in('両方','雇用統計','CPI','発表のない日','会合も足す'):
            o=[X[k][1][0],X[k+1][1][0]];k+=2;e=[np.array([x[2] for x in t[0]]) for t in o];s=[np.array([x[1] for x in t[0]]) for t in o];al=np.concatenate(e);v=[x.mean() for x in e];dy=[t[1] for t in o];gn=[G[j].gain(dy[j].values,(G[1-j].c[G[1-j].wk].std(),dy[1-j].values[G[1-j].wk].std())) for j in(0,1)]
            print(nm,lab,'回数',[len(x) for x in e],'費用後',r(v),'÷誤差',round(al.mean()/(al.std(ddof=1)/len(al)**.5),2),'位置 %d'%((W<min(v)).mean()*100) if lab=='両方' else '','金利上げ',r(x[y>0].mean() for x,y in zip(e,s)),'下げ',r(x[y<0].mean() for x,y in zip(e,s)),'差',r(gn),flush=True)
