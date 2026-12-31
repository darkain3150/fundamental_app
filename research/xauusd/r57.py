"""57巡目: 1つの持ち高の口座を新しく書く(大きさの変化にも合わせる)。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd
from numba import njit
import r56
from r56 import *
K=15./1e5   # 1lot・0.001$ = 15円 = 1,000万円の0.00015%
@njit
def life(w,O,H,L,C,LV,ST,U,NG,scale,fl,fee,out):
    """w: 目標(価格0.001$あたり資金の%)。+8%に届くたび100%からやり直す。戻り: 到達, 失格, -7%に触れた回数, 最悪の日, 最低, 最大の含み損, 売買回数, 止めた回数"""
    n=len(C);E=100.;base=100.;f=1.;day=-1;rest=False;lot=0.;ent=0.;blk=9.;wait=-1
    hit=bad=low=nt=ns=0;wd=0.;mn=100.;m1=100.;mo=0.
    for i in range(n):
        if i and lot!=0:                                   # 休みの間の動きと金利
            E+=lot*(O[i]-C[i-1])*K
            if lot>0: E-=lot*LV[i-1]*K*NG[i]/365
        if U[i]!=day:
            day=U[i];base=E;rest=False;f=min(1.,max(fl,(E-93.)/7.))
            if E>106.: f=min(f,.5)
        done=0
        if wait>=0:
            if U[i]==wait: continue
            wait=-1
        t=w[i];s=np.sign(t)
        if blk!=9. and s!=blk: blk=9.
        if rest or blk!=9.: t=0.
        t=np.sign(t)*min(30.,np.floor(abs(t)*scale*f/K*100+1e-9)/100)
        if ST[i]: t=np.sign(lot)*min(abs(lot),abs(t)) if t*lot>0 else 0.
        if t!=lot:
            if t*lot>0:
                if abs(t)>abs(lot): ent=(ent*lot+O[i]*(t-lot))/t
            else: ent=O[i]
            E-=abs(t-lot)*fee*K;nt+=1;lot=t
        if out is not None: out[i]=lot
        if lot!=0:
            p=L[i] if lot>0 else H[i];worst=E+lot*(p-O[i])*K;fo=min(0.,lot*(O[i]-ent)*K);fw=min(0.,lot*(p-ent)*K);cut=1e9;why=0
            if worst<=base*.965: cut=max(0.,E-base*.965);why=1
            if fw<=-2.1 and max(0.,2.1+fo)<cut: cut=max(0.,2.1+fo);why=2
            if why:
                E-=cut;mo=min(mo,fo-cut);E-=abs(lot)*fee*K;nt+=1;ns+=1;wd=min(wd,E/base-1);mn=min(mn,E);m1=min(m1,E);blk=np.sign(lot);lot=0.
                if why==1: rest=True;blk=9.
                if E<base*.95 or E<90.: done=-1
            else:
                mo=min(mo,fw);wd=min(wd,worst/base-1);mn=min(mn,worst);m1=min(m1,worst);E+=lot*(C[i]-O[i])*K
                if worst<base*.95 or worst<90.: done=-1
                elif E-abs(lot)*fee*K>=108.: done=1;nt+=1
        elif E<base*.95 or E<90.: done=-1
        if done:
            if done>0: hit+=1
            else: bad+=1
            if m1<=93.: low+=1
            E=100.;base=100.;lot=0.;blk=9.;rest=False;m1=100.;wait=U[i];day=-1
    if m1<=93.: low+=1
    return hit,bad,low,wd*100,mn-100,mo,nt,ns
def job(s):
    o=[];
    for a in(0.,1.,2.):
        A,B,O_,H_,L_,C_,LV,ST_,U,N=r56.hist(s,a);o+=[life(A+B,O_,H_,L_,C_,LV,ST_,U,N,float(t),fl,200.,None) for a2,fl,t in JJ if a2==a]
    return o
if __name__=='__main__':
    z=job(-1)
    with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(job,range(500),chunksize=10)),float)
    T=table(z,X);T['売買/月']=[round(x[6]/47,0) for x in z];T['止めた']=[x[7] for x in z];print(T.round(2).to_string());print('通過',(T.通過=='★').sum());print('終了')
