"""資金管理の比較(M)。勝ち負けが独立で損益額が同じという、資料に最も有利な前提。コスト分だけ勝率を下げる。"""
from bets import *
import pandas as pd
@njit(cache=True)
def sim(k,p,u,cap,guard,NP,seed,MO=12,DM=21,TD=4):
    np.random.seed(seed);dq=0;hit=0;tot=0.;mx=0.;brk=0;allhit=0;stuck=0;T=np.zeros(NP);nb=0;sb=0.
    for q in range(NP):
        s1,z1=new();s2,z2=new();eq=1.;wd=0.;dead=False;pl=False;pz=False;bad=False;h=0;st=False
        for m in range(MO):
            if eq>=1.1: wd+=eq-1.;eq=1.
            ms=eq
            if not dead:
                for d in range(DM):
                    e0=eq
                    for t in range(TD):
                        lim=1e9
                        if cap>0: lim=cap
                        if guard: lim=min(lim,eq-.935,eq-e0*.97)
                        U=int(np.floor(lim/u+1e-9)) if lim<1e8 else 10**9
                        if U<1:
                            if eq-.935<u: st=True
                            continue
                        x=np.random.random()
                        if k<4:
                            b=min(want(k,s1,z1),U);w=x<p;eq+=b*u if w else -b*u;step(k,s1,z1,b,w);r=b
                        else:
                            if U<2:
                                if eq-.935<2*u: st=True
                                continue
                            b1=min(want(3,s1,z1),U//2);b2=min(want(3,s2,z2),U-b1);w1=x<p;w2=(not w1) and x<2*p
                            eq+=(b1 if w1 else -b1)*u+(b2 if w2 else -b2)*u;step2(s1,z1,s2,z2,b1,w1,b2,w2);r=b1+b2
                        nb+=1;sb+=r
                        if r*u>mx:mx=r*u
                        if eq<=e0*.95 or eq<=.9: dead=True;break
                    if dead: break
            g=eq/ms-1 if ms>0 else -1.
            if dead and ms==eq: g=-1.
            a=g<0;z=(g>=0)&(g<.01)
            if (a and pl) or (z and pz): bad=True
            pl=a;pz=z
            if g>=.02: h+=1
        dq+=dead;stuck+=st;hit+=h;allhit+=h==MO;brk+=bad;T[q]=eq+wd-1
    return dq/NP,stuck/NP,hit/NP/MO,allhit/NP,brk/NP,T,mx,sb/nb
if __name__=='__main__':
    from eng import *
    D=Data('2025-12-31 23:59').D;w=.5*D.atr.mean();c=.4/w/2;print(f'日足ATR平均 {D.atr.mean():.1f}$、幅0.5ATR={w:.1f}$、コストで下がる勝率 {c*100:.2f}%')
    print('各行: 失格率 / 内部上限で売買不能 / 月2%達成率 / 全月達成 / 連続条件で破棄 / 12か月損益の平均・中央値・下位5% / 最大リスク / 平均単位')
    for e in(0,.03,.05):
        for u in(.0025,.005):
            for gd in(False,True):
                for k,n in enumerate(('等倍','倍賭け','分解MC','分解管理MC','二数列')):
                    r=sim(k,.5-c+e,u,.03 if gd else 0.,gd,20000,1);T=r[5]*100
                    print(f"優位+{e*100:.0f}% 単位{u*100:.2f}% {'上限あり' if gd else '資料どおり'} {n:6s} | {r[0]*100:5.1f} {r[1]*100:5.1f} {r[2]*100:5.1f} {r[3]*100:4.1f} {r[4]*100:5.1f} | {T.mean():+6.2f} {np.median(T):+6.2f} {np.percentile(T,5):+6.1f} | {r[6]*100:6.1f}% {r[7]:.2f}",flush=True)
