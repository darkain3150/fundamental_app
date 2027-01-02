"""199巡目: FOMCの日に2年金利が動いた向きへ。決めごとは ../xauusd/TICK_RESULTS.md。使い方: fomc199.py mat | (なし)"""
import re,html,os,sys,numpy as np,pandas as pd
ARG=sys.argv[1:];sys.argv=sys.argv[:1];import fx,season176 as q,rate181 as r
from concurrent.futures import ProcessPoolExecutor
R=os.environ['XAU_WORK'].rstrip('/')+'/';D=pd.Timestamp;MS={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
txt=lambda p:re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(p).read())))
def meets():
    o=[]
    for y in range(2005,2021):
        S=set(re.findall(rf'([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d+)(?:-(\d+))? Meeting - {y}',txt(R+f'old{"05" if y<2015 else ""}/fomc{y}.html')))
        o+=[D(y,MS[m.split('/')[-1][:3]],int(c or a)) for m,a,c in S]
    x=txt(R+'probe/fomc.html');b=x[x.index('2021 FOMC Meetings'):];b=b[:b[10:].index('FOMC Meetings')+5]
    o+=[D(2021,MS[m.split('/')[-1][:3]],int(c)) for m,a,c in re.findall(r'\b([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d+)-(\d+)\*? Statement',b) if m.split('/')[-1][:3] in MS];return pd.DatetimeIndex(sorted(set(o)))
def zs():
    s=pd.read_csv(R+'ext158/DGS2.csv',index_col=0,parse_dates=True,na_values='.').iloc[:,0].dropna();d=s.diff();return (d/d.rolling(250).std().shift()).clip(-2,2).dropna()
def events():
    z=zs();M=meets();i=pd.Index(z.index).get_indexer(M);nx=lambda k:z.index[k+1];ok=i>=0;k=i[ok];near=np.zeros(len(z),bool)
    for a in z.index.searchsorted(M): near[max(a-3,0):a+4]=True
    F=[(nx(a),float(z.iloc[a])) for a in k if abs(z.iloc[a])>0];O=[(nx(a),float(z.iloc[a])) for a in np.flatnonzero(~near[:-1]) if abs(z.iloc[a])>0 and z.index[a]<D(2021,7,1)]
    return M,z,F,O
def wrap(nm,S,day,h,s,sh): return r.gold(S,day,h,-s,sh) if nm=='金' else r.legs(S,'USD',day,h,s,sh)
def unit(a):
    nm,S,E,sh=a;Sd=q.Side(S,fx.Box(S));o={}
    for w in sh:
        Y=[];W=[]
        for d,s in E:
            v=[wrap(nm,Sd,d,h,s,w) for h in(5,20)]
            if any(x is None for x in v): continue
            Y.append(pd.concat(v).groupby(level=0).sum()/2);W.append((d,s))
        o[w]=([(d,s,y.sum()) for (d,s),y in zip(W,Y)],(pd.concat(Y).groupby(level=0).sum() if Y else pd.Series(dtype=float)).reindex(Sd.ud).fillna(0.) if w==0 else None)
    return (nm,S,sh[0]),o
if __name__=='__main__':
    M,z,F,O=events()
    if 'mat' in ARG:
        v=pd.Series(M.year).value_counts().sort_index();print('会合',v.to_dict());rg=dict(A=(D(2006,2,1),D(2015,1,1)),B=(D(2015,4,1),D(2021,7,1)))
        for n,(a,b) in rg.items(): f=[abs(s) for d,s in F if a<=d<b];g=[abs(s) for d,s in O if a<=d<b];print(n,'会合',len(f),'平均|z|',round(np.mean(f),2),'ほか',len(g),round(np.mean(g),2),'上げの割合',round(np.mean([s>0 for d,s in F if a<=d<b]),2))
        sys.exit()
    SH=[k for k in range(-60,61,5) if k];J=[(nm,S,F,[0]+SH) for nm in('金','ドル') for S in'AB']+[(nm,S,O,[0]) for nm in('金','ドル') for S in'AB']
    with ProcessPoolExecutor(2) as Q: X=list(Q.map(unit,J))
    Ss={s:q.Side(s,fx.Box(s)).g for s in'AB'};f=lambda v:[round(float(x),3) for x in v]
    for nm in('金','ドル'):
        a=[o for k,o in X if k[0]==nm];T=a[:2];U=a[2:];e=[np.array([x[2] for x in t[0][0]]) for t in T];sg=[np.array([x[1] for x in t[0][0]]) for t in T];g=[np.array([x[2] for x in t[0][0]]) for t in U];al=np.concatenate(e);mn=lambda v:[x.mean() for x in v]
        W=np.array([min(np.mean([x[2] for x in t[w][0]]) for t in T) for w in SH]);dy=[t[0][1] for t in T];G=[Ss['A'],Ss['B']]
        gn=[G[k].gain(dy[k].values,(G[1-k].c[G[1-k].wk].std(),dy[1-k].values[G[1-k].wk].std())) for k in(0,1)]
        print(nm,'回数',[len(x) for x in e],'1回の費用後',f(mn(e)),'÷誤差',round(al.mean()/(al.std(ddof=1)/len(al)**.5),2),'位置',round((W<min(mn(e))).mean()*100),'会合でない日',[len(x) for x in g],f(mn(g)),'z1あたり 会合',f(x.sum()/abs(s).sum() for x,s in zip(e,sg)),'金利上げ',f(x[s>0].mean() for x,s in zip(e,sg)),'下げ',f(x[s<0].mean() for x,s in zip(e,sg)),'候補2への差',f(gn),flush=True)
