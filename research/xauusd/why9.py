"""T023 逆算: 1時間足の仮説329本(4〜8巡目)、既存の当日の流れ、その合成。XAU_TF=15。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from port5 import *
from logics6 import L6
from logics7 import L7
from logics8 import L8
FS=(('box4_tr.pkl',L4),('box5h_tr.pkl',L5),('box6h_tr.pkl',L6),('box7h_tr.pkl',L7),('box8h_tr.pkl',L8))
def mat(q): return q.pivot_table(index='d',columns='仮説',values='R',aggfunc='sum').reindex(ds).fillna(0)
cc=[x for x in Q.columns if '銀' not in x and x not in OVER];sd_=Q[cc].rolling(120,min_periods=30).std().shift();QQ=(Q[cc]/sd_).replace([np.inf,-np.inf],np.nan).clip(-5,5).fillna(0)
if __name__=='__main__':
    t=why.load(FS,ds);X=mat(t);b_=t[t.向き=='買'];XB=mat(b_);o=why.norm_(XB.sum(axis=1));f=t[t.向き=='売'];XS=mat(f)
    why.write('T023_box',[why.report('1時間足329本の全部',why.norm_(X.sum(axis=1)),X,t),why.report('1時間足の買いだけ',o,XB,b_),why.report('1時間足の売りだけ',why.norm_(XS.sum(axis=1)),XS,f),why.report('既存の当日の流れだけ',q0,QQ),why.report('既存の流れ+1時間足の買い(0.5)',q0+.5*o/o.std(),XB,b_,base=q0,wt=.5)])
