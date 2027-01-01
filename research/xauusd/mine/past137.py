"""137巡目: 候補2を 2005〜2014年に当てる。決めごとは TICK_RESULTS.md。引数: check(2015〜2021年で手順の検査) / 05(本番)"""
import os,sys,re,glob,html,pickle,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE))
import base,cells,rb_sig as g,r59,r60,r61,r63,r65,r72,r76,r100
from r64 import pnl
MODE=sys.argv[1];R=g.R;sr=lambda y:round(float(y.mean()/y.std()*252**.5),3);M=rb_path.M
def fomc05():
    """会合の最終日の 14:15(ニューヨーク)。2011年以降の記者会見のある日は 12:30。サーバー時刻は +7時間"""
    o=[];ms={m:i+1 for i,m in enumerate('January February March April May June July August September October November December'.split())}
    for y in range(2005,2015):
        x=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(f'{R}old05/fomc{y}.html').read())));S=set(re.findall(rf'([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d+)(?:-(\d+))? Meeting - {y}',x));print(y,'会合',len(S),end=' ')
        for m,a,c in S: o.append(pd.Timestamp(y,ms[m.split('/')[-1]],int(c or a))+pd.Timedelta('21h15min'))
    print();return pd.Series(sorted(o))
def load(which):
    if which=='old' and MODE=='check': F=r59.bars('20[12]*');ev=r60.ev_old().t
    else: r59.N_=R+'old05/';F=r59.bars('20*');ev=fomc05()
    F=F.sort_values('k').reset_index(drop=True);ms=F.k.values*g.FIVE;return F,ms,None,g.newsstop(ms,ev)
r59.N_=r61.OLD
dff0,D0,U0,V0,W0=base.get();t1=None;q=M+'t1.pkl'
if not os.path.exists(q):
    T=r63.table('old',r61.rates(),.0106,False);s=np.minimum(r63.sh(T[r65.A0:'2018-06-30']),r63.sh(T['2018-07-01':'2021-06-30']));s[(T!=0).sum()<300]=np.nan;pickle.dump([tuple(map(int,x)) for x in s.sort_values(ascending=False).index[:20]],open(q,'wb'))
t1=pickle.load(open(q,'rb'));print('時刻の20通り',t1)
A=np.c_[U0['old'],V0['old']];c=np.linalg.lstsq(A,W0['old'],rcond=None)[0];assert np.abs(A@c-W0['old']).max()<1e-6*np.abs(W0['old']).max()
r59.N_=r61.OLD;memo=load('old');r65.load=r72.load=lambda w:memo;D=r72.light('old');D['j']=np.flatnonzero(np.r_[(D['ms'][1:]//1800000)!=(D['ms'][:-1]//1800000),False]);dff=dff0
if MODE=='05': d=pd.read_csv(R+'old05/dff.csv',index_col=0,parse_dates=True).iloc[:,0];dff=pd.concat([d,dff0]);dff=dff[~dff.index.duplicated()].sort_index()
U=r65.clock('old',t1);V=r76.series(D,(0.,.5,1))
def days(X_):
    X={}
    for k in X_: z=g.ny(X_[k]['ms']);z=pd.DatetimeIndex(z.tz_localize(None) if z.tz is not None else z);X[k]=(z+pd.Timedelta('7h')).normalize()
    s=pd.concat([pd.Series(X_[k]['C'].astype(float),index=X[k]) for k in X]);s=s.groupby(level=0).agg(['last','size']);return X,s[(s['size']>=60)&(s.index.dayofweek<5)]['last']
X0=r100.make(D0);cs=1/pnl(D0['old'],X0['old'],dff0,base.A0,base.A2,.0053,True).std();r100.days=days;X=r100.make({'old':D})['old'];Z=dict(時刻=c[0]*U,流れ=c[1]*V,日足=cs*X);W=sum(Z.values())
if MODE=='check':
    i=np.searchsorted(D['ms'],D0['old']['ms']);assert (D['ms'][i]==D0['old']['ms']).all();w0=W0['old']+cs*X0['old'];e=np.abs(W[i]-w0);print('持ち高の最大の差/最大の持ち高',e.max()/np.abs(w0).max(),'違う足',int((e>1e-9*np.abs(w0).max()).sum()),'停止の違い',int((D['st'][i]!=D0['old']['st']).sum()))
ms=D['ms'];b=ms//1800000;j=np.flatnonzero(np.r_[False,b[1:]!=b[:-1]]);nt,rt,_=r59.nights(ms,dff);cf=np.cumsum(np.nan_to_num(np.r_[0,(D['C']*rt)[:-1]]*nt/36500));O=D['O'][j].astype(float);N=np.nan_to_num(D['N'][j]);dO=np.r_[np.diff(O),0.];fin=np.r_[np.diff(cf[j]),0.];day=ms[j]//86400000;ud,di=np.unique(day,return_inverse=True);wk=(ud+3)%7<5;dt=pd.to_datetime(ud,unit='D');nd=len(ud);B0=np.zeros(len(j),np.int64)
def y(w,cost=.0086):
    a=np.zeros(nd);k=np.zeros(nd);cells.parts(w[j],dO,fin,N,np.zeros(len(j),bool),B0,np.zeros(1),di,cost,a,k);return a-k
SEG=[('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01')] if MODE=='check' else [('2006-02-01','2015-01-01'),('2006-02-01','2010-01-01'),('2010-01-01','2015-01-01')]+[(f'{q}-{"02" if q==2006 else "01"}-01',f'{q+1}-01-01') for q in range(2006,2015)]
Y={k:(y(w),y(w,1e-12)) for k,w in dict(Z,候補2=W).items()};hold={'ずっと買い':np.where(D['N']>0,1/np.where(D['N']>0,D['N'],1),0.)};Y['ずっと買い']=(y(hold['ずっと買い']),y(hold['ずっと買い'],1e-12))
print('足',len(ms),'日',int(wk.sum()),'N>0',float((N>0).mean().round(3)),'金利の欠け',int(np.isnan(rt).sum()),'広がりの中央pips',np.median(memo[0].sp.values)/100,'停止の節目/年',round(float(D['st'][j].sum()/(wk.sum()/252)),0))
for a,e in SEG: p=wk&(dt>=a)&(dt<e);print(a[:7],e[:7],'日',int(p.sum()),{k:(sr(v[0][p]),sr(v[1][p])) for k,v in Y.items()})
np.savez(M+f'past_{MODE}.npz',ms=ms,C=D['C'],T=Z['時刻'],W=W,O=D['O'],N=D['N'],st=D['st'],j=j,dO=dO,fin=fin,di=di,ud=ud)
