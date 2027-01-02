"""208巡目: 広がりが急に広い時の見送りと、ロットの刻み。決めごとは TICK_RESULTS.md。使い方: spr208.py 費用(neg|real) 見送り(0|1) 刻みの逆数(100|10000) 組(0|2)"""
import sys,os;A=sys.argv[1:];sys.argv=sys.argv[:1];import types,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));s=open(H+'/rb_acct.py').read();skip=int(A[1]);G=A[2]
def r(a,b):
    global s;assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
r('cT,mins,DE,d0,mon):','cT,mins,DE,d0,mon,lim,cnt):');r('DE[s],D0,mon)','DE[s],D0,mon,LIM[int(t[0])],CNT[s])');r('/K*100+1e-9)/100)',f'/K*{G}+1e-9)/{G})')
r('                s[2]=0;act=tgt!=lot','                if abs(tgt)>abs(lot) or tgt*lot<0:\n                    if s[2]!=s[21+2]: cnt[c,0]+=1;s[23]=s[2]\n                    if a[i]-b[i]>=lim:\n                        if s[2]!=cnt[c,2]: cnt[c,1]+=1;cnt[c,2]=s[2]\n                        if SK:\n                            if tgt*lot>=0: continue\n                            tgt=0.\n                s[2]=0;act=tgt!=lot')   # s[23] は型0(+8%で戻す)では使われていない
s=s.replace('SK:',('True' if skip else 'False')+':')
R_=types.ModuleType('rb_acct');R_.__file__=H+'/rb_acct.py';sys.modules['rb_acct']=R_;R_.LIM={};R_.CNT=np.zeros((1,3));exec(compile(s,'rb_acct_208','exec'),R_.__dict__)
import acct203 as C,judge58 as J
_l=R_.load;med={}
from threading import Lock
def m0(f): z=np.load(f);return float(np.median(z['a'].astype(float)-z['b']))
_L=Lock()
def load(f):
    t,a,b=_l(f);med[f]=float(np.median(a-b));k=R_.FILES.index(f);p=R_.FILES[max(k-1,0)];q=med.get(p) or m0(p)
    if A[0]=='neg':                                              # 実際の広がりが重い費用を超える時だけ、その値のまま残る
        P=C.P90[f.split('/')[-1][:4]];assert 2.4*q>P,(f,q,P)
        t,a,b=C.neg(f)
    R_.LIM[int(t[0])]=2.4*q;return t,a,b
C._l=_l;R_.load=load;i=int(A[3]);B=pd.Timestamp('2023-01-31');E=pd.Timestamp('2026-12-01');yr=(E-B).days/365.25
Z,T,cT,mins,S=R_.run([(18.,1,0.,0.,0,(B-pd.Timestamp(0)).days)],C.F(i));j,m=J.judge(Z[0],S[0],R_.run.DE[0],R_.run.days,yr)
print(C.NM[i],*A[:3],'建て・増やしの注文',int(R_.CNT[0,0]),'うち広い時',int(R_.CNT[0,1]),{k:(float(v) if hasattr(v,'item') else v) for k,v in j.items() if k in('到達','年','失格','月平均','最低','最悪日','マイナス月')},J.spread(mins[0],B,E))
np.save(C.W+'s208_'+'_'.join(A)+'.npy',R_.run.DE[0])
