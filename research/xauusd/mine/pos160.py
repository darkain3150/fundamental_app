"""160巡目: 先物の混み具合(反対側)とGLDの資金の流れ(同じ側)を20年で測る。決めごとは TICK_RESULTS.md"""
import os,sys,numpy as np,pandas as pd
from math import erf
H_=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,os.path.dirname(H_))
p=os.path.join(H_,'late148.py');s_=open(p,encoding='utf-8').read();G={'__file__':p};exec(compile(s_[:s_.index("B=open_(")],p,'exec'),G);open_,run,bd,sr,cc,M,judge=[G[k] for k in('open_','run','bd','sr','cc','M','judge')]
import r93,rb_sig as g
X0=os.environ['XAU_WORK'];a,b=pd.read_csv(X0+'/cot160/old.csv',parse_dates=[0]),pd.read_csv(X0+'/cot92.csv',parse_dates=[0]);b.columns=a.columns;q=a.merge(b,on=a.columns[0]);print('重なる週',len(q),'食い違い',int((q.iloc[:,2:5].values!=q.iloc[:,6:9].values).sum()));x=pd.concat([a[a.iloc[:,0]<b.iloc[0,0]],b]);x.columns=['d','n','oi','l','s'];x=x.reset_index(drop=True);print('COT 週',len(x),'最大の空き(日)',int(x.d.diff().dt.days.max()),'重複',int(x.d.duplicated().sum()),x.n.unique())
v=(x.l-x.s)/x.oi;z=((v-v.rolling(156).mean())/v.rolling(156).std()).clip(-2,2)/2;z[(x.d>='2025-09-30')&(x.d<'2026-01-01')]=np.nan;COT=-pd.Series(z.values,index=x.d+pd.Timedelta('8D')).dropna();FL=r93.flow();print('GLD 始まり',FL.index[0].date())
def pos(B,Z):
    d=(g.ny(B.ms)+pd.Timedelta('7h')).normalize();d=pd.DatetimeIndex(d.tz_localize(None) if d.tz is not None else d).values;i=np.searchsorted(Z.index.values,d,side='right')-1;k=np.maximum(i,0);u=np.where((i>=0)&(d-Z.index.values[k]<=np.timedelta64(10,'D')),Z.values[k],0.);return np.where(B.N>0,u/np.where(B.N>0,B.N,1),0.)
A,B=open_('lex_past.npz'),open_('lex_select.npz');P5=np.load(M+'past_05.npz');cA=P5['W'][np.searchsorted(P5['ms'],A.ms)];cB=judge.cand2(B);net_=lambda X,w:(lambda z:z[0]-z[1])(run(X,w));rng=np.random.default_rng(160);OUT={}
for t,X,c in(('2006〜2014年',A,cA),('2015〜2024年',B,cB)):
    P=[X.wk&(X.db==i) for i in range(3)]+[X.wk];F=lambda v:[round(float(sr(v[p])),2) for p in P];print('==',t,'検査 候補2',F(net_(X,c)));base=bd(X,c);a0=net_(X,base);ps=dict(混み具合の反対=pos(X,COT),資金の流れ=pos(X,FL));ps['等分']=sum(w/run(X,w)[0][X.wk].std() for w in list(ps.values()));vc=run(X,c)[0][X.wk].std()
    for n,w in ps.items():
        g_,k=run(X,w);r=g_-k;a1=net_(X,bd(X,c+.5*vc/g_[X.wk].std()*w));x_,y_=a0[X.wk],a1[X.wk];m=len(x_)//5;u_,v_=x_[:m*5].reshape(m,5),y_[:m*5].reshape(m,5);i=rng.integers(m,size=(2000,m));f=lambda y:y.mean(1)/y.std(1)*252**.5;d=f(v_[i].reshape(2000,-1))-f(u_[i].reshape(2000,-1));dd=float(sr(y_)-sr(x_));OUT.setdefault(n,[]).append((dd,float(d.std())));print(' ',n,'値のある割合',round(float((w!=0).mean()),2),'買いの時間',round(float((w>0).mean()),2),'費用前',F(g_),'費用後',F(r),'候補2との相関',round(float(cc(r[X.wk],a0[X.wk])),2),'差',[round(float(sr(a1[p])-sr(a0[p])),3) for p in P],'0以下%',round(float((d<=0).mean()*100),1),'誤差',round(float(d.std()),3))
for n,o in OUT.items(): d,e=np.array(o).T;w=1/e**2;m=(d*w).sum()/w.sum();se=w.sum()**-.5;print(n,'ならした差',round(float(m),3),'誤差',round(float(se),3),'0以下の見込み%',round(50*(1-erf(m/se/2**.5)),1))
os.remove(M+'late148_tmp.npz')
