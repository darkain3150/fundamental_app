"""ティック検証の4巡目(買いだけ)。使い方は r1.py と同じ。数値は結果を見る前に1通りだけ決めた。"""
import numpy as np,pandas as pd,r1
from r1 import rs,lag,rmax,rmin
r1.NAMES={'浅い押し':'4時間上げた後の下げが浅く、下げの間は更新が少ない。手放す人がいない → 15分の高値を超えたら買う。押しの底が間違い',
'上海の寄り':'上海の昼の取引が始まる01:00 UTCの30分後に、直前8時間の平均より安い。現物の買い手には安い仕入れ → 買う',
'安値の切り上げ':'1時間ごとの安値が3回続けて上がり、1時間の高値を超える。安く買おうとする人が待てなくなった → 買う。直近1時間の安値が間違い',
'値決めの後':'ロンドン午後の値決め(15:00)へ向けて1時間下げた。値決めの売りは時刻で終わる → 5分後に買う',
'軽い安値':'8時間の安値を更新したのに、更新数は直前4時間の最多の7割以下で、値がすぐ戻る。投げる人がもう少ない → 買う。その安値が間違い',
'夜の保有':'当日が上げで終わった日の、休場明けの1時間後から8時間持つ。昼に買えなかった人の買いが、薄い時間に続く → 買う'}
def signals(s):
    m=s['m'];i=s['i'];H1=rs(np.abs(m-lag(m,3600)),14400)/14400;ok=(i>=28800)&(H1>0)&(s['age']<3000);c=s['cnt'];n=len(m)
    r30=rs(c,1800)/1800;r5=lag(rs(c,18000)/18000,1800);T=pd.DatetimeIndex(pd.to_datetime(s['sec'],unit='s',utc=True));L=T.tz_convert('Europe/London')
    U=np.asarray(T.hour*3600+T.minute*60+T.second);K=np.asarray(L.hour*3600+L.minute*60+L.second)
    h4,l4,h15,l30=rmax(s['hi'],14400),rmin(s['lo'],14400),lag(rmax(s['hi'],900),1),rmin(s['lo'],1800)
    a,b,d=rmin(s['lo'],3600),None,None;b=lag(a,3600);d=lag(a,7200);hh=lag(rmax(s['hi'],3600),1);l8=lag(rmin(s['lo'],28800),1);w=rs(m,28800)/28800
    o={}
    def add(k,c,S,P,X): c=c&ok&(S>0);c&=~lag(c,1);j=np.where(c)[0];o[k,'買']=(j,np.ones(len(j),dtype=np.int64),S[j],P[j],np.full(len(j),X*1000))
    leg=h4-l4;l1=a
    add('浅い押し',(m-lag(m,14400)>=2*H1)&(h4-l30<=.3*leg)&(h4-l30>=.3*H1)&(r30<=.9*r5)&(m>h15),m-l30+.2*H1,2*(m-l30)+.4*H1,14400)
    add('上海の寄り',(U>=5400)&(U<5460)&(m<w),1.5*H1,3*H1,14400)
    add('安値の切り上げ',(a>b)&(b>d)&(m>hh),m-a+.1*H1,2*(m-a),14400)
    add('値決めの後',(K>=54300)&(K<54360)&(m-lag(m,3600)<=-H1),1.5*H1,2*H1,14400)
    nl=s['lo']<l8;last=np.maximum.accumulate(np.where(nl,np.arange(n),-1));rec=(last>=0)&(np.arange(n)-last<=900)&(np.arange(n)-last>=60);p=l8[np.maximum(last,0)]
    add('軽い安値',rec&(r30<=.7*rmax(r30,14400))&(m>=p+.2*H1),m-l30+.1*H1,3*H1,14400)
    gap=np.diff(s['sec'],prepend=s['sec'][0])>=3000;g=np.maximum.accumulate(np.where(gap,np.arange(n),-1));z=np.maximum(g,0);day=m[np.maximum(z-1,0)]-m[np.maximum(z-82000,0)]
    add('夜の保有',(g>=0)&(np.arange(n)-g>=3600)&(np.arange(n)-g<3660)&(day>0),2*H1,0*H1,28800)
    return o
r1.signals=signals;r1.LO,r1.HI=3600,21600
if __name__=='__main__': r1.main()
