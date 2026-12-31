"""ティック検証の2巡目。更新・スプレッド・道のりを数十分〜数時間の売買に使う。使い方は r1.py と同じ。数値は結果を見る前に1通りだけ決めた。"""
import sys,numpy as np,pandas as pd,r1
from r1 import rs,lag,rmax,rmin
r1.NAMES={'見えない受け':'30分間、気配は片側へ動かされ続けているのに値が進まない。大きな相手が受けている → 受けている側へ',
'人の増加':'1時間の更新数が直前5時間の2倍以上に増え、同時に値が動いた。新しい参加者が来た → その向き。動きの始点が間違い',
'広がり後の再開':'30分平均のスプレッドが5時間平均の1.5倍に開き、平常へ戻った。値付けが新しい値で落ち着いた → 開いてからの動きの向き',
'まっすぐ':'1時間の値動きが、秒ごとの道のりに比べて最も無駄がない部類。分けて出している大口がいる → 同じ向き',
'端での消耗':'8時間の端にいて、更新は多いのに1時間の値幅が進まない。押す側が尽きる → 逆へ、8時間の真ん中まで',
'衝撃の定着':'60秒の急変から30分たっても半分戻らない。戻す側がいない → 同じ向き。急変の始点が間違い'}
def signals(s):
    n=s['n'];m=s['m'];i=s['i'];ix=np.arange(n);x60=m-lag(m,60);V=rs(np.abs(x60),1800)/1800
    H1=rs(np.abs(m-lag(m,3600)),14400)/14400;ok=(i>=18000)&(H1>0)&(s['age']<3000);c=s['cnt']
    r1h=rs(c,3600)/3600;r5=lag(rs(c,18000)/18000,3600);x1=m-lag(m,3600);x30=m-lag(m,1800)
    push=rs(np.sign(s['au']+s['bu']-s['ad']-s['bd']),1800)/1800;pa=rs(push,14400)/14400;ps=np.sqrt(np.maximum(rs(push**2,14400)/14400-pa**2,1e-12))
    sp30=rs(s['sp'],1800)/1800;sp5=lag(rs(s['sp'],18000)/18000,1800);wide=sp30>=1.5*sp5;lastw=np.maximum.accumulate(np.where(wide,ix,-1));st=np.maximum.accumulate(np.where(wide&~lag(wide,1),ix,-1));st[st<0]=0
    calm=(sp30<=1.1*sp5)&(lastw>=0)&(ix-lastw<=7200);xs=m-m[np.maximum(st-1800,0)]
    path=rs(np.abs(m-lag(m,1)),3600);eff=np.abs(x1)/np.maximum(path,1);ea=rs(eff,14400)/14400;es=np.sqrt(np.maximum(rs(eff**2,14400)/14400-ea**2,1e-12))
    h1,l1,h8,l8=rmax(s['hi'],3600),rmin(s['lo'],3600),rmax(s['hi'],28800),rmin(s['lo'],28800)
    y=lag(x60,1800);V0=lag(V,1860);p0=lag(m,1860);o={}
    for d,u in((1,'買'),(-1,'売')):
        def add(k,c,S,P,X): c=c&ok&(S>0);c&=~lag(c,1);j=np.where(c)[0];o[k,u]=(j,np.full(len(j),d),S[j],P[j],np.full(len(j),X*1000))
        add('見えない受け',(-d*(push-pa)>=2.5*ps)&(d*x30>=-.1*H1),H1,2*H1,14400)
        add('人の増加',(r1h>=2*r5)&(d*x1>=H1),d*x1,3*H1,14400)
        add('広がり後の再開',calm&(d*xs>=.5*H1),d*xs,2*d*xs,14400)
        add('まっすぐ',(eff-ea>=2.5*es)&(d*x1>=H1),H1,3*H1,14400)
        near=(l1<=l8+1) if d>0 else (h1>=h8-1);e=l1 if d>0 else h1;mid=(h8+l8)/2
        add('端での消耗',near&(i>=28800)&(r1h>=1.3*r5)&(h1-l1<=H1),d*(m-e)+.5*H1,d*(mid-m),14400)
        add('衝撃の定着',(d*y>=4*V0)&(d*(m-p0)>=.5*d*y),d*(m-p0),2*d*(m-p0),14400)
    return o
r1.signals=signals;r1.LO,r1.HI=3600,21600
if __name__=='__main__': r1.main()
