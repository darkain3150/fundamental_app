"""34巡目の取引の数の差を特定する。5分足の計算(r32の③)から取引の一覧を作り、ティックの一覧(r34)と1件ずつ照合する。"""
import io,contextlib,runpy,numpy as np,pandas as pd,r32
from r26 import *
with contextlib.redirect_stdout(io.StringIO()): Z=runpy.run_path('r34.py',run_name='__main__')['Z']
r,b,o,c=r32.go(3);sg=np.sign(o);q=np.where(sg!=np.append(0,sg[:-1]))[0];X=[]
for i,j in zip(q,np.append(q[1:],len(o)-1)):
    if sg[i]!=0: X.append((sg[i],r23.TS[i],r23.TS[j],O[i],O[j]))
X=pd.DataFrame(X,columns=['d','ti','to','pi','po']);print('5分足',len(X),'(sim の数',c,') ティック',len(Z));ny=lambda t:pd.to_datetime(t,unit='ms',utc=True).dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d %a %H:%M')
m=pd.merge_asof(X.sort_values('ti'),Z[['d','ti','to','pi','po']].rename(columns=dict(ti='t2',to='to2',pi='p2',po='q2')).assign(d=lambda x:x.d.astype(float)).sort_values('t2'),left_on='ti',right_on='t2',by='d',direction='nearest',tolerance=600000)
A=m[m.t2.isna()];B=Z[~Z.ti.isin(m.t2)];C2=m[m.t2.notna()&((m.to-m.to2).abs()>600000)]
for n,x in(('5分足だけ',A),('ティックだけ',B),('終わりが違う',C2)): print(n,len(x),'向き',x.d.value_counts().to_dict(),'損益合計pips',round((x.d*(x.po-x.pi)).sum()/100,1));print(pd.DataFrame(dict(d=x.d,ti=ny(x.ti),to=ny(x.to),**({'to2':ny(x.to2)} if 'to2' in x and len(x) and x.to2.notna().any() else {}))).head(14).to_string())
g=m[m.t2.notna()];print('一致',len(g),'1件ごとの差pips 中央・95%',((g.d*(g.po-g.pi))-(g.d*(g.q2-g.p2))).abs().quantile([.5,.95]).div(100).round(2).tolist())
