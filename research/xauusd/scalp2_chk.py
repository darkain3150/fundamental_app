"""T059 点検: 「欧州開始の上抜けの後、範囲の上端で待つ」買いを、時間帯・範囲の長さ・指値の位置・利確・損切りを変えて測る。どれかを選ぶためではなく、残り方を見る。"""
import scalp2 as Q
from scalp2 import *
def mk(a=605,b=690,k=120,sl=3.,ad=.3,tp='c+a',mx=30):
    e=lambda s:np.nan_to_num(np.asarray(np.broadcast_to(eval(s,dict(F)),n),float));T_=f'P(MX(h,{k}),5)';sg=e(f'(m>={a})&(m<{b})&(c>{T_}+2*a)&(P(c,5)<={T_})')>0
    f=lambda s:np.asarray(eval(s,dict(F)),float);return sg,f(f'{T_}+{ad}*a'),f(f'{T_}-{sl}*a'),f(tp),e(f'c>{T_}+9*a')>0,25,np.zeros(n,bool),mx
J=2
def row(nm,**k):
    T,D,_=oneL(J,w=mk(**k));y=[round(float(T.損益[t[T.i].year==z].mean()),2) for z in(2023,2024,2025)];print(nm,len(T),'回 1回$',round(T.損益.mean(),2),'年別',y,'合計R',round(D.sum(),1),'勝率',round((T.損益>0).mean()*100))
row('元')
for s in range(65,1325,85): row(f'時間帯 {s//60}:{s%60:02d}から85分',a=s,b=s+85)
for k in(45,60,90,150,180,240): row(f'範囲{k}分',k=k)
for x in(-.5,0,.6,1.): row(f'指値 上端{x:+}a',ad=x)
for x in(2.,4.,5.): row(f'損切り{x}a',sl=x)
for x in('c-.5*a','c+3*a','c+6*a'): row('利確 '+x,tp=x)
for x in(15,60,120): row(f'最長{x}分',mx=x)
