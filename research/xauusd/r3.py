"""ティック検証の3巡目。使い方は r1.py と同じ。数値は結果を見る前に1通りだけ決めた。"""
import numpy as np,r1
from r1 import rs,lag,rmax,rmin
r1.NAMES={'枯れ':'4時間大きく動いた後、更新が平常の6割以下に減り、30分新しい端を付けない。押していた側がいなくなった → 逆へ。端が間違い',
'動きやすさ':'更新1回あたりの動きが、片側だけ大きい。その側の注文が薄い → 薄い側へ',
'急変の取り消し':'60秒の急変が、30分以内に全部戻る。急変で入った側が逃げる → 戻した向き。急変の端が間違い',
'値付けの自信':'8時間の端で、スプレッドがいつもより狭い。値付け業者が新しい値を怖がっていない → 抜けた向き',
'多く付いた値':'更新で重みを付けた8時間の平均から大きく離れた後に戻り、5分たっても抜けない。そこで建てた人が守る → 離れていた側へ',
'急増の終わり':'更新の急増を伴う動きの後、更新が急増時の4割以下に落ちる。来た人が帰った → 逆へ、動きの半分まで'}
def signals(s):
    n=s['n'];m=s['m'];i=s['i'];H1=rs(np.abs(m-lag(m,3600)),14400)/14400;ok=(i>=28800)&(H1>0)&(s['age']<3000);c=s['cnt']
    r10=rs(c,600)/600;r30=rs(c,1800)/1800;r1h=rs(c,3600)/3600;r5=lag(rs(c,18000)/18000,3600);V=rs(np.abs(m-lag(m,60)),1800)/1800
    h30,l30,h4,l4,h8,l8=rmax(s['hi'],1800),rmin(s['lo'],1800),rmax(s['hi'],14400),rmin(s['lo'],14400),rmax(s['hi'],28800),rmin(s['lo'],28800)
    dm=np.diff(m,prepend=m[0]);up=rs(np.maximum(dm,0),3600)/np.maximum(rs(s['au']+s['bu'],3600),1);dn=rs(np.maximum(-dm,0),3600)/np.maximum(rs(s['ad']+s['bd'],3600),1)
    imp=np.log(np.maximum(up,1e-6)/np.maximum(dn,1e-6));ia=rs(imp,14400)/14400;iz=np.sqrt(np.maximum(rs(imp**2,14400)/14400-ia**2,1e-12))
    sp30=rs(s['sp'],1800)/1800;sp5=lag(rs(s['sp'],18000)/18000,1800);w=rs(m*np.maximum(c,1e-9),28800)/rs(np.maximum(c,1e-9),28800)
    x60=m-lag(m,60);pk=rmax(r10,7200);x2=m-lag(m,7200);h2,l2=rmax(s['hi'],7200),rmin(s['lo'],7200);o={}
    for d,u in((1,'買'),(-1,'売')):
        def add(k,c,S,P,X): c=c&ok&(S>0)&(P>0);c&=~lag(c,1);j=np.where(c)[0];o[k,u]=(j,np.full(len(j),d),S[j],P[j],np.full(len(j),X*1000))
        e4=l4 if d>0 else h4;f4=h4 if d>0 else l4;e30=l30 if d>0 else h30;b=d*(m-e4)
        add('枯れ',(d*(f4-e4)>=2.5*H1)&(b<=.4*d*(f4-e4))&(r30<=.6*r5)&(d*(e30-e4)>0),b+.3*H1,.5*d*(f4-e4),14400)
        add('動きやすさ',d*(imp-ia)>=2.5*iz,H1,2*H1,14400)
        # 急変: 過去30分の中で最大の逆向きの60秒の動きが4V以上で、今はその始まりの値を超えて戻っている
        big=rmax(-d*x60,1800);v0=lag(V,1800);top=lag(m,1800);e=l30 if d>0 else h30
        add('急変の取り消し',(big>=4*v0)&(d*(m-top)>=0)&(d*(top-e)>=.7*big),d*(m-e),1.5*d*(m-e),14400)
        ex=(s['hi']>=h8-1) if d>0 else (s['lo']<=l8+1);add('値付けの自信',ex&(sp30<=.85*sp5),H1,3*H1,14400)
        far=rmax(s['hi']-w,7200) if d>0 else rmax(w-s['lo'],7200);t5=rmin(d*(m-w),300);near=lag(rmin(np.abs(m-w),300),300)
        add('多く付いた値',(far>=2*H1)&(near<=.1*H1)&(t5>=0)&(d*(m-w)<=.5*H1),.6*H1,1.5*H1,14400)
        mv=(h2-m) if d>0 else (m-l2);add('急増の終わり',(pk>=2.5*r5)&(r10<=.4*pk)&(-d*x2>=1.5*H1),.8*H1,.5*-d*x2,14400)
    return o
r1.signals=signals;r1.LO,r1.HI=3600,21600
if __name__=='__main__': r1.main()
