"""221巡目: 失格の5条件。決めごとは TICK_RESULTS.md。使い方: five221.py test / five221.py 甲|乙"""
import sys,os;A=sys.argv[1:];sys.argv=sys.argv[:1];import types,numpy as np,pandas as pd
import judge58 as J
if A[0]=='test':
    z=np.zeros(20);z[7]=z[8]=100;print('正常',J.five(z)['五条件'])
    for nm,i,v in(('日次・全体',1,1),('3%',17,-3.01),('10秒',9,21),('30日',12,31*864e5)): y=z.copy();y[i]=v;print(nm,J.five(y)['五条件'])
    sys.exit()
H=os.path.dirname(os.path.abspath(__file__));s=open(H+'/rb_acct.py').read()
def r(a,b):
    global s;assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
if A[0]=='乙': r("elif fl<=-2.1: s[11]=3","elif s[16]+fl<=-2.1: s[11]=3")
R_=types.ModuleType('rb_acct');R_.__file__=H+'/rb_acct.py';sys.modules['rb_acct']=R_;exec(compile(s,'rb_acct_221','exec'),R_.__dict__)
import acct203 as C
R_.load=C.neg;B=pd.Timestamp('2023-01-31');E=pd.Timestamp('2026-12-01');yr=(E-B).days/365.25;o=pd.Timestamp(0)
Z,T,cT,mins,S=R_.run([(18.,1,0.,0.,0,(B-o).days)],C.F(int(A[1]) if len(A)>1 else 2));j,m=J.judge(Z[0],S[0],R_.run.DE[0],R_.run.days,yr);t=pd.DataFrame(T[0,:cT[0]],columns=['a','b','side','p','lot','why','mx'])
print(A[0],{k:(float(v) if hasattr(v,'item') else v) for k,v in j.items()},J.spread(mins[0],B,E),'群',len(t),'確定 -3%以下の群',int((t.p<=-3).sum()),'一番悪い群',t.p.nsmallest(4).round(2).tolist(),'理由3',int((t.why==3).sum()),'群の長さ(日) 中央・最大',round((t.b-t.a).median()/864e5,1),round((t.b-t.a).max()/864e5,1))
