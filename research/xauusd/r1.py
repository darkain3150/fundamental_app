"""ティック検証の1巡目。8つの考え方×買い/売り(別々に集計)。使い方: r1.py 開始 終了 出力名
V = 直前30分の「60秒の値幅」の平均(0.001$)。数値はすべて Claude が先に1通りだけ決めたもので、結果を見て選んでいない。
比較: 同じ損切り・利確・時間のまま、入る時刻だけを後ろへ10〜60分ずらした30通り(同じ相場つきで、合図だけを外す)。"""
import sys,os,numpy as np,pandas as pd,tk
from concurrent.futures import ProcessPoolExecutor
from numpy.lib.stride_tricks import sliding_window_view as sw
def rs(x,w): c=np.concatenate([[0.],np.cumsum(x)]);i=np.arange(1,len(c));return c[i]-c[np.maximum(i-w,0)]
def lag(x,k): return np.concatenate([np.full(k,x[0]),x[:-k]])
def rmax(x,w): return pd.Series(x).rolling(w,min_periods=1).max().values
def rmin(x,w): return pd.Series(x).rolling(w,min_periods=1).min().values
LO,HI=600,3600   # 比較のためにずらす秒数
NAMES={'吸収':'急に動いた後も更新は多いのに、15秒間新しい端を付けない。ぶつける側の注文を受け切った相手がいる → 逆へ。半値で終える',
'急ぎ':'60秒で大きく動き、更新が急増し、スプレッドは開いていない。値を気にしない側がまだ残る → 同じ向き',
'開き戻し':'スプレッドが2倍に開いて閉じた。値付け業者が引いた間の空白の値動きは埋まる → 開く前の値へ',
'開き受入':'スプレッドが2倍に開いて閉じた後も、値が元へ戻っていない。新しい値で値付けが再開した → 同じ向き',
'片側先行':'30秒間、片側の気配だけが寄っていく。寄せている側が急いでいる → その向き',
'数量偏り':'気配の数量が片側へ、いつもの3倍以上偏る。厚い側が支える → 厚い側の逆へは動きにくい',
'詰まり抜け':'15分の幅が狭い所から、更新の増加を伴って抜ける。待っていた注文が出る → 抜けた向き。反対の端が間違い',
'抜け失敗':'1時間の端を越えて60秒以内に中へ戻る。越えた所で入った人が逃げる → 逆へ。越えた先の端が間違い、真ん中で終える'}
def signals(s):
    n=s['n'];m=s['m'];i=s['i'];d60=m-lag(m,60);V=rs(np.abs(d60),1800)/1800;ok=(i>=3600)&(V>0)&(s['age']<3000)
    c=s['cnt'];r60=rs(c,60)/60;R=rs(c,1800)/1800;sp30=rs(s['sp'],1800)/1800;sx=rmax(s['spx'],60)
    h15,l15,h60,l60=rmax(s['hi'],15),rmin(s['lo'],15),rmax(s['hi'],60),rmin(s['lo'],60)
    H,L=lag(rmax(s['hi'],900),1),lag(rmin(s['lo'],900),1);HH,LL=lag(rmax(s['hi'],3600),60),lag(rmin(s['lo'],3600),60)
    closed=(s['sp']<=1.1*sp30)&(sx>=2*sp30);pre=lag(m,90)
    ask=rs(s['au']-s['ad'],30);bid=rs(s['bu']-s['bd'],30);tot=rs(c,30)
    q=np.where(c>0,np.log((s['bv']+1e-9)/(s['av']+1e-9)),0.);q60=rs(q,60)/60;qa=rs(q60,1800)/1800;qs=np.sqrt(np.maximum(rs(q60**2,1800)/1800-qa**2,1e-12))
    o={}
    for d,u in((1,'買'),(-1,'売')):
        x=d*d60;e60=l60 if d>0 else h60;e15=l15 if d>0 else h15;far=lag(h60,30) if d>0 else lag(l60,30)
        depth=d*(far-e60);back=d*(m-e60)
        def add(k,c,S,P,X): c=c&ok&(S>0);c&=~lag(c,1);j=np.where(c)[0];o[k,u]=(j,np.full(len(j),d),S[j],P[j],np.full(len(j),X*1000))
        add('吸収',(depth>=3*V)&(d*(e15-e60)>0)&(r60>=2*R)&(back<.4*depth),back+V*.5,.5*depth-back,600)
        add('急ぎ',(x>=3*V)&(r60>=2*R)&(sx<=1.5*sp30),1.5*V,3*V,300)
        g=d*(pre-m);add('開き戻し',closed&(g>=1.5*V),g,g,600)
        add('開き受入',closed&(-g>=1.5*V),-g,-2*g,600)
        lead=(d*bid-d*ask) if d>0 else (d*ask-d*bid);add('片側先行',(lead>=.25*tot)&(tot>=30)&(d*(m-lag(m,30))>=.5*V),1.5*V,3*V,300)
        add('数量偏り',(d*(q60-qa)>=3*qs)&(r60*60>=30),1.5*V,3*V,300)
        w=H-L;brk=(m>H) if d>0 else (m<L);add('詰まり抜け',brk&(w<=5*V)&(r60>=1.5*R),d*(m-(L if d>0 else H)),2*w,1800)
        out=(l60<LL) if d>0 else (h60>HH);inn=(m>LL) if d>0 else (m<HH);mid=(HH+LL)/2;add('抜け失敗',out&inn,back+.5*V,d*(mid-m),3600)
    return o
def week(f):
    x=tk.load(f);s=tk.secs(*x);t,a,b=x[:3];o=[];rng=np.random.default_rng(int(os.path.basename(f)[:10].replace('-','')))
    for (k,u),(j,D,S,P,X) in signals(s).items():
        S=np.maximum(S,1.);P=np.where(P==0,0.,np.maximum(P,1.));T=s['sec'][j]*1000;g=~tk.stops(T);n0=len(T);T,D,S,P,X=[z[g] for z in(T,D,S,P,X)]
        def go(T,rep,delay=300,real=False):
            w=tk.run(t,a,b,T,D[:len(T)] if rep<0 else D,S,P,X,delay,tk.HOLD,tk.SP,tk.SL,real,True);z=pd.DataFrame(w,columns=['ti','to','q','r','mae','d','i','S']);z['rep']=rep;z['k']=k;z['u']=u;z['sig']=n0;return z
        o+=[go(T,-1),go(T,-2,1000),go(T,-3,300,True)]
        for r in range(30):
            y=T+rng.integers(LO,HI,len(T))*1000;q=np.argsort(y,kind='stable');y=y[q];h=~tk.stops(y)
            w=tk.run(t,a,b,y[h],D[q][h],S[q][h],P[q][h],X[q][h],300,tk.HOLD,tk.SP,tk.SL,False,True);z=pd.DataFrame(w,columns=['ti','to','q','r','mae','d','i','S']);z['rep']=r;z['k']=k;z['u']=u;z['sig']=n0;o.append(z)
    return pd.concat(o)
def main():
    a,b,out=sys.argv[1:];F=tk.weeks(a,b)
    with ProcessPoolExecutor(3) as p: Z=pd.concat(p.map(week,F))
    Z['m']=pd.to_datetime(Z.ti,unit='ms').dt.strftime('%m');Z['R']=Z.q/Z.S;Z.to_parquet(os.environ['XAU_WORK']+f'/duka/{out}.pq')
    print('週',len(F),'月',sorted(Z.m.unique()))
    for (k,u),z in Z.groupby(['k','u'],sort=False):
        g=z[z.rep==-1];
        if len(g)<20: print(k,u,'件数不足',len(g));continue
        P=z[z.rep>=0].groupby('rep').q.mean();v=lambda r:round(z[z.rep==r].q.mean()/100,2);h=(g.to-g.ti)/1000
        print(f"{k}{u} 件数{len(g)} 平均pips{v(-1)} 費用前{round(v(-1)+4,2)} 遅れ1秒{v(-2)} 実気配{v(-3)} ずらし平均{P.mean()/100:.2f} 順位{(P<g.q.mean()).mean()*100:.0f}% 勝率{(g.q>0).mean()*100:.0f} 勝ち{g.q[g.q>0].mean()/100:.1f} 負け{g.q[g.q<=0].mean()/100:.1f} 平均R{g.R.mean():.3f} 保有中央{h.median():.0f}秒 10秒未満{(h<10).mean()*100:.0f}% 月別pips",(g.groupby('m').q.sum()/100).round().astype(int).tolist())
if __name__=='__main__': main()
