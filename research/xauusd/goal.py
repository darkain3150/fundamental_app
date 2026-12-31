"""T012 月2%の到達確率を最大にするロット。月の下限Lと目標bの間で、残り日数と途中の損益から日々の値幅(変動率)を決める(到達問題の理論解。上限付き)。
日次の損益だけの計算で、日中の動きは見ていない(④で確かめる)。"""
import sys,io,contextlib,numpy as np
from scipy.stats import norm
from numba import njit
z_=np.linspace(-4,4,4001);cdf=norm.cdf(z_)
@njit(cache=True)
def path(r,nd,Lm,cap,b,tot,dl,z_,cdf,fix,lock):
    """r=1日の損益(標準偏差1)。nd=各月の日数。返り値=月次(月初の資金比)、最低資金、失格相当の日。"""
    E=1.;k=0;M=np.zeros(len(nd));lo=1.;dq=0
    for m in range(len(nd)):
        if E>=1.1: E=1.
        s=E;T=s*(1+b);F=max(s*(1-Lm),1-tot)
        for d in range(nd[m]):
            if (lock and E>=T) or E<=F+1e-6: k+=1;continue
            if fix>0: v=fix
            else:
                x=(E-F)/(T-F);i=np.searchsorted(cdf,x);z=z_[min(i,4000)];v=min((T-F)*np.exp(-z*z/2)/2.5066/np.sqrt(nd[m]-d),cap)
            v=min(v,(E-F)/1.);g=max(v*r[k],-dl*E);g=max(g,-(E-F)*1.1);
            E+=g;k+=1;lo=min(lo,E)
            if E<.9 or g<-.05*E: dq+=1
        M[m]=E/s-1
    return M,lo,dq
def judge(M):
    n=M<0;z=(M>=0)&(M<.01);c=lambda a:(a[1:]&a[:-1]).any();return (M>=.02).mean(),M.mean(),c(n),c(z),c(n|z)
if __name__=='__main__':
    print('理論: 到達確率 = Φ(Φ^-1(L/(L+2)) + 月のシャープ)');
    for S_ in(1,1.5,2,2.4,3,4): print(f'  年シャープ{S_}: '+' '.join(f'下限{L}% {norm.cdf(norm.ppf(L/(L+2))+S_/12**.5)*100:.0f}%' for L in(2,3,4,5,6)))
    g=np.random.default_rng(0);nd=np.full(36,21);N=4000
    print('試算(36か月、正規分布、4000回): 達成率の中央 / 8.5割以上の割合 / 連続なし(原文の読み) / 両方 / 最低資金の中央と1%点');
    for S_ in(1.5,2.4,3,4):
        for nm,fx,lk,L,cap in(('固定0.8%',.008,0,.99,1),('固定+到達で停止',.008,1,.05,1),('可変',0,1,.03,.012),('可変',0,1,.045,.012),('可変',0,1,.06,.012),('可変',0,1,.045,.009)):
            o=[];lo=[];dq=0
            for _ in range(N): M,l,q=path(g.standard_normal(756)+S_/252**.5,nd,L,cap,.0205,.065,.03,z_,cdf,fx,lk);o.append(judge(M));lo.append(l);dq+=q>0
            o=np.array(o,float);a=o[:,0]>=.85;k=(o[:,2]+o[:,3])==0;print(f'  シャープ{S_} {nm:9s} 下限{L*100:.1f} 上限{cap*100:.1f} 達成{np.median(o[:,0])*100:.0f}% 8.5割{a.mean()*100:3.0f}% 連続なし{k.mean()*100:3.0f}% 両方{(a&k).mean()*100:3.0f}% 平均{o[:,1].mean()*100:+.2f}% 最低{(np.median(lo)-1)*100:.1f}/{(np.percentile(lo,1)-1)*100:.1f}% 失格{dq/N*100:.1f}%')
