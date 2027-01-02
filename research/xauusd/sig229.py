"""229巡目: 候補3の合図を部品から組み直し、数値を1つずつ動かした合図を $XAU_WORK/s229/ に書く。決めごとは TICK_RESULTS.md"""
import sys,os,inspect;sys.argv=sys.argv[:1];sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'mine')]
import numpy as np,pandas as pd,base,r60,r63,r65,r76,r100,acct203 as C
from r64 import pnl
O=C.W+'s229/';os.makedirs(O,exist_ok=True)
def re_(f,mod,*ab):
    """関数の文を書き換えて作り直す。元の文が1回だけ現れることを確かめる"""
    s=inspect.getsource(getattr(f,'py_func',f))
    for a,b in ab: assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    d=dict(mod.__dict__);exec(s,d);return d[f.__name__]
dff,D,U,V,_=base.get();N1={k:D[k] for k in('old','22','now')};S0=r100.make(D);sd=lambda w:pnl(D['old'],w,dff,base.A0,base.A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']),1/sd(S0['old']));s=sd(c[0]*U['old']+c[1]*V['old']+c[2]*S0['old'])*252**.5
u,v,z=U['now'],V['now'],S0['now'];now=D['now'];mk=lambda u,v,z:(c[0]*u+c[1]*v+c[2]*z)/s;o=np.load(C.F(0));F2=np.load(C.F(2))['w'];print('候補2の組み直しの差',float(np.abs(mk(u,v,z)-o['w']).max()/np.abs(o['w']).max()))
# 時刻の形: 順位の表を25本まで
pk=re_(r65.picks,r65,('.index[:20])','.index[:25])'));q=pk()[2];c20=r65.clock('now',q[:20]);print('時刻の差',float(np.abs(c20-u).max()/np.abs(u).max()))
def flow(k=1.,w=.5):
    n=r76.NS;r76.NS=tuple(int(round(x*k)) for x in n);x=r76.series(now,(0.,w,1));r76.NS=n;return x
def slope(a=2,b=1.5,L=(5,10,20)):
    w=re_(r100.walk,r100,('e-2*u',f'e-{a}*u'),('pk-1.5*u',f'pk-{b}*u'));m=re_(r100.make,r100,('(5,10,20)',repr(L)));m.__globals__['walk']=w;return m(D)['now']
# 案2
import recent as r;r.P=C.W+'mine/HIDDEN203.pkl';r.RG['X']=('2018-01-01','2023-01-03','2026-12-01');m=r.patch();import case188 as k8
d=m.bars('X');g=m.engine.Side(m.engine.W+'X.npz');B=k8.Base('X',d,g)
def p2(*ab):
    f=re_(k8.sig,k8,*ab) if ab else k8.sig;q=k8.go(B,f(B,2,5))[1];w=np.zeros(len(d))
    for D_,E,X,why in zip(q.D,q.E,q.X,q.w): w[int(E):int(X)+(0 if why in(2,5) else 1)]=D_
    w=np.where(B.N>0,w/np.where(B.N>0,B.N,1),0.);return pd.Series(w,index=d.ms.values).reindex(o['ms']).fillna(0.).values,len(q)
t,n0=p2();i=t!=0;x=(np.load(C.F(1))['w'])[i]/t[i];h=float(np.median(x));print('案2の差',float(np.abs(x/h-1).max()),'取引',n0);bb=float(np.median(((F2-mk(u,v,z)/1.)[i])/t[i])) if 0 else None
# F(2)=(w0+t*h/2)/k
k=float(np.median(((o['w']+t*h/2)/np.where(F2==0,np.nan,F2))[F2!=0]));W0=(mk(u,v,z)+t*h/2)/k;print('組の差',float(np.abs(W0-F2).max()/np.abs(F2).max()),'割る数',round(k,3))
dC=np.r_[np.diff(now['C'].astype(float)),0];yy=pd.to_datetime(o['ms'],unit='ms');per=(yy>='2023-01-31')&(yy<'2026-12-01');dd=(o['ms']//86400000)[per]
def vol(w): a=(w*dC)[per];return pd.Series(a).groupby(dd).sum().std()
v0=vol(W0);R=[]
def out(nm,a=u,b=v,e=z,y=t,f=.5,n=None):
    w=(mk(a,b,e)+y*h*f)/k;q=v0/vol(w);j=len(R);np.savez(O+f'{j:02d}.npz',ms=o['ms'],w=w*q,st=o['st']);R.append(nm);print(f'{j:02d}',nm,'そろえた倍率',round(q,3),'元との相関',round(float(np.corrcoef((w*dC)[per],(W0*dC)[per])[0,1]),3),'案2の取引' if n else '',n or '',flush=True)
out('元のまま')
for w in(.4,.6): out(f'流れの戻り {w}',b=flow(w=w))
for w in(.8,1.25): out(f'流れの長さ {w}倍',b=flow(k=w))
for w in(15,25): out(f'時刻の本数 {w}',a=r65.clock('now',q[:w]))
out('時刻を30分遅らせる',a=r65.clock('now',[(x[0],(x[1]+1)%48,*x[2:]) for x in q[:20]]))
for w in(1.6,2.4): out(f'傾きの損切り {w}',e=slope(a=w))
for w in(1.2,1.8): out(f'傾きの追う損切り {w}',e=slope(b=w))
for w in((4,8,16),(6,12,24)): out(f'傾きの長さ {w}',e=slope(L=w))
for nm,*L in[('案2 帯の幅 0.14%',('E*1.00175,E*.99825','E*1.0014,E*.9986')),('案2 帯の幅 0.21%',('E*1.00175,E*.99825','E*1.0021,E*.9979')),('案2 帯の平均 29',('T15.c.values,36','T15.c.values,29')),('案2 帯の平均 43',('T15.c.values,36','T15.c.values,43')),
  ('案2 利確 2.4',('R.update(g=[3],q=[1],mx=2,gap=4','R.update(g=[2.4],q=[1],mx=2,gap=4')),('案2 利確 3.6',('R.update(g=[3],q=[1],mx=2,gap=4','R.update(g=[3.6],q=[1],mx=2,gap=4')),('案2 包み足の下限 0.078%',('c*.00098','c*.00078')),('案2 包み足の下限 0.118%',('c*.00098','c*.00118')),
  ('案2 1時間足の平均 44',('H1.c.values,55','H1.c.values,44')),('案2 1時間足の平均 66',('H1.c.values,55','H1.c.values,66')),('案2 損切りの余白 0.4$',('c-(D-.5*B.px),(U+.5*B.px)-c','c-(D-.4*B.px),(U+.4*B.px)-c')),('案2 損切りの余白 0.6$',('c-(D-.5*B.px),(U+.5*B.px)-c','c-(D-.6*B.px),(U+.6*B.px)-c'))]: y,n=p2(*L);out(nm,y=y,n=n)
for w in(.4,.6): out(f'案2を足す比 {w}',f=w)
out('抜く 時刻',a=u*0);out('抜く 流れ',b=v*0);out('抜く 傾き',e=z*0);out('抜く 案2',y=t*0);open(O+'names.txt','w').write('\n'.join(R))
