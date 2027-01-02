"""207巡目: 候補3と候補2を、持ち越しの上乗せと守りの決済の遅れで動かす。決めごとは TICK_RESULTS.md。使い方: rob207.py 遅れ(ミリ秒) 上乗せ,上乗せ 組の番号(0=候補2 2=候補3)"""
import sys,os;A=sys.argv[1:];sys.argv=sys.argv[:1];import re,types,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));src=open(H+'/rb_acct.py').read();src,n=re.subn(r'(s\[11\]=[123];s\[10\]=t\[i\])\+300',r'\1+'+A[0],src);assert n==3
R_=types.ModuleType('rb_acct');R_.__file__=H+'/rb_acct.py';sys.modules['rb_acct']=R_;exec(compile(src,'rb_acct_delay','exec'),R_.__dict__)
import acct203 as C,judge58 as J
R_.load=C.neg;add=[float(x) for x in A[1].split(',')];i=int(A[2]);B=pd.Timestamp('2023-01-31');E=pd.Timestamp('2026-12-01');yr=(E-B).days/365.25
Z,T,cT,mins,S=R_.run([(18.,1,x,0.,0,(B-pd.Timestamp(0)).days) for x in add],C.F(i))
for k,x in enumerate(add):
    j,m=J.judge(Z[k],S[k],R_.run.DE[k],R_.run.days,yr)
    print(C.NM[i],'遅れ',int(A[0])/1000,'秒 上乗せ',x,'% |',J.spread(mins[k],B,E),j,flush=True)
