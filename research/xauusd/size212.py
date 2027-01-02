"""212巡目: 大きさを減らす決まりの4通り。決めごとは TICK_RESULTS.md。使い方: size212.py 通り(1〜4) [start]"""
import sys,os;A=sys.argv[1:];sys.argv=sys.argv[:1];import types,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));s=open(H+'/rb_acct.py').read();V=int(A[0])
def r(a,b):
    global s;assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
if V>1: r("                if E>106. and mode==0.: s[7]=min(s[7],.5)\n","")
if V==3: r('s[7]=min(1.,max(flr,(E-93.)/7.))','s[7]=min(1.,max(flr,(E-90.)/7.))')
if V==4: r('s[7]=min(1.,max(flr,(E-93.)/7.))','s[7]=1.');r('abs(g)*sc*s[7]/K','abs(g)*sc*min(1.,max(0.,(E/s[6]-.965)/.035))/K')
R_=types.ModuleType('rb_acct');R_.__file__=H+'/rb_acct.py';sys.modules['rb_acct']=R_;exec(compile(s,'rb_acct_212','exec'),R_.__dict__)
import acct203 as C,judge58 as J
R_.load=C.neg;B=pd.Timestamp('2023-01-31');E=pd.Timestamp('2026-12-01');yr=(E-B).days/365.25;o=pd.Timestamp(0)
if len(A)>1:
    b=pd.date_range(B,'2026-06-01',freq='42D');Z,T,cT,mins,S=R_.run([(18.,1,0.,0.,0,(x-o).days) for x in b],C.F(2),3000)
    f=[mins[k,0] for k in range(len(b))];m=np.array([(x[0]/864e5-(c-o).days)/30.44 if x[0]>0 else np.nan for x,c in zip(f,b)]);ok=np.array([x[0]>0 and x[2]==1 for x in f]);h=np.sort(np.where(ok,m,np.inf))
    print('通り',V,'開始日',len(b),'失格のあった通り',int((Z[:,1]>0).sum()),'最初に届く前の失格',int(sum(x[0]>0 and x[2]!=1 for x in f)),'届いていない',int((~ok).sum()),'最初の+8%まで(月) 中央',round(float(np.median(h)),1),'90%点',round(float(h[int(.9*(len(h)-1))]),1),'最低',round(float(Z[:,4].min()-100),2));sys.exit()
Z,T,cT,mins,S=R_.run([(18.,1,0.,0.,0,(B-o).days)],C.F(2));j,m=J.judge(Z[0],S[0],R_.run.DE[0],R_.run.days,yr)
print('通り',V,{k:(float(v) if hasattr(v,'item') else v) for k,v in j.items()},J.spread(mins[0],B,E),'最低',round(Z[0,4]-100,2),'最悪日',round(Z[0,3]*100,2))
