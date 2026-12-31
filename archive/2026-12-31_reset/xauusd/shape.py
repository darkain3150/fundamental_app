"""T015 建玉の組み方が違う個別の組み立て。向きの的中や先の値動きの相関は測らない(R29)。売買手順どおりに動かした口座の損益だけを見る。
判断は1分足の確定時、約定は次の足の始値(買い +0.35/売り -0.05)。損切りは足の中で不利な側を先に判定。当日決済(23:30)。指標前後と UTC 0:00〜0:15 は新規を止める。
1単位の賭け=その組み立てが崩れた時に閉じる損失幅 C×日足ATR。"""
from eng import *
from events import events,blocked
N={0:'両側の待ち伏せ(アジア高安。片方が崩れたら反対へ1回だけ)',1:'両建ての片外し(同時に建て、範囲を出た側の負けを閉じて残りを追従)',2:'刻みの往復(前日の値幅の中だけ、1段ごとに利確、範囲を出たら全部閉じる)',3:'支え3段の買い集め(支えを失うまで。平均コストへ戻れば全部閉じる)',4:'戻り2段の売り(上の節目で売り、当日の下端で買い戻す)',5:'買いの積み増し(押し安値が切り上がるたびに足す。押し安値割れで全部閉じる)',6:'売りの積み増し(戻りなく落ちる間だけ足す。落ちた分の3割戻しで全部閉じる)',7:'在庫の調整(平均コストからの離れに応じて在庫を持ち、離れ過ぎたら閉じる)'}
CP={0:.5,1:.5,2:.6,3:.6,4:.5,5:.5,6:.4,7:.6}
@njit(cache=True)
def day(k,o,h,l,c,m,blk,a,ph,pl,pc,C,T,T0):
    n=len(o);px=np.zeros(64);d=np.zeros(64);ti=np.zeros(64,np.int64);nt=np.zeros(64);np_=0;pnl=np.zeros(2);dead=False;st=0;f=0;ah=-1e9;al=1e9;sv=0.;sw=0.;dh=-1e9;dl=1e9;slo=-1e9;shi=1e9;last=0.;ext=0.;stg=-1;cb=0;worst=0.
    for i in range(n-1):
        # 不利な側: 組み立て全体の含み損が C×ATR に達したら閉じる
        adv=pnl.sum()
        L_=0.;S_=0.
        for j in range(np_):
            if d[j]>0: L_+=1
            else: S_+=1
        bid=l[i] if L_>=S_ else h[i]
        for j in range(np_): adv+=(bid-.05-px[j]) if d[j]>0 else (px[j]-bid-.35)
        worst=min(worst,adv)
        close=0   # 1=全部 2=買いだけ 3=売りだけ 4=個別(利確)
        hit=np.zeros(64)
        if np_ and adv<=-C*a: close=1;dead=True
        x=c[i];mm=m[i];dh=max(dh,h[i]);dl=min(dl,l[i]);sv+=x;sw+=1;vw=sv/sw
        if 180<=mm<540: ah=max(ah,h[i]);al=min(al,l[i])
        q=(mm%5==4);op=0.   # 新しく建てる向き
        lo2=l[max(0,i-120):i+1].min();hi1=h[max(0,i-60):i+1].max()
        ok=(not dead) and (not blk[i+1]) and 540<=mm<1260 and i>120
        if mm>=1409: close=1;dead=True
        if k==0 and close==0:
            if np_==0 and ok and st<2:
                if x>ah and f!=1: op=1;f=1;st+=1
                elif x<al and f!=-1: op=-1;f=-1;st+=1
            elif np_:
                if d[0]>0 and (x<(ah+al)/2 or (x>px[0]+.4*a and x<=lo2+1e-9)): close=1
                if d[0]<0 and (x>al+.6*(ah-al) or (x<px[0]-.3*a and x>=hi1-1e-9)): close=1
        elif k==1 and close==0:
            if st==0 and ok and mm>=600: op=2;st=1;last=x
            elif st==1 and np_==2:
                w=max(.15*a,(ah-al)/2)
                if x>last+w: close=3;st=2
                elif x<last-w: close=2;st=3
            elif st==2 and np_ and x<=lo2+1e-9: close=1
            elif st==3 and np_ and x>=hi1-1e-9: close=1
        elif k==2 and close==0:
            g=.12*a
            if x>ph+.1*a or x<pl-.1*a:
                if np_: close=1
            else:
                if stg<0 and ok: stg=1;last=x
                if stg>=0:
                    for j in range(np_):
                        if (d[j]>0 and x-.05>=px[j]+g) or (d[j]<0 and x+.35<=px[j]-g): hit[j]=1;close=4
                    if ok and np_<6 and close==0:
                        if x<=last-g: op=1;last=x
                        elif x>=last+g: op=-1;last=x
        elif k==3 and close==0:
            lv=np.sort(np.array([pc,min(al,pc),pl]))[::-1]
            if np_:
                av=px[:np_].mean()
                if x>vw and x-.05>av: close=1
                elif x<lv[2]-.1*a: close=1;dead=True
            if ok and close==0 and st<3 and x<lv[st]-.01 and x>lv[2]-.1*a: op=1;st+=1
        elif k==4 and close==0:
            lv0=vw+.25*a;lv1=ph
            if np_:
                if x<dl+.15*(dh-dl): close=1
                elif x>max(ph,dh-.01)+.1*a: close=1;dead=True
            if ok and close==0 and q and x<o[i-4]:
                if st==0 and dh>lv0 and x<dh-.05*a and x>vw+.1*a: op=-1;st=1
                elif st==1 and np_ and x>px[0]+.15*a: op=-1;st=2
        elif k==5 and close==0:
            if mm%15==14 and i>90:
                z=l[i-45:i-14].min();z0=l[i-90:i-44].min();z1=l[i-14:i+1].min()
                sl=z<z0 and z<z1 and x>vw   # 山谷の谷が確定
                if sl and z>slo+.05*a and ok and np_<4 and x>o[0]:
                    if slo>-1e8: op=1
                    slo=z
                elif sl and np_==0: slo=z
            if np_ and x<slo: close=1;slo=-1e9
        elif k==6 and close==0:
            if np_==0:
                hh=h[max(0,i-60):i+1].max()
                if ok and hh-x>.3*a and x<=l[max(0,i-60):i+1].min()+.05*a and x<vw: op=-1;ext=x;last=x;shi=hh
            else:
                ext=min(ext,l[i])
                if x>ext+.3*(shi-ext): close=1
                elif ok and x<last-.2*a and np_<4: op=-1;last=x
        elif k==7 and close==0:
            sd=max(.12*a,.25*(dh-dl));z=(x-vw)/sd;tg=0
            if abs(z)>3.: close=1 if np_ else 0;dead=True
            elif q:
                tg=int(np.floor(-z)) if z<0 else -int(np.floor(z));cur=int(d[:np_].sum())
                if tg>cur:
                    if cur<0: close=3
                    elif ok: op=1
                elif tg<cur:
                    if cur>0: close=2
                    elif ok: op=-1
        e=o[i+1]
        if close:
            w=0
            for j in range(np_):
                go=close==1 or (close==2 and d[j]>0) or (close==3 and d[j]<0) or (close==4 and hit[j]>0)
                if go:
                    p=(e-.05-px[j]) if d[j]>0 else (px[j]-e-.35);pnl[0 if d[j]>0 else 1]+=p;T.append((T0+0.,d[j],p,float(i+1-ti[j])))
                else: px[w]=px[j];d[w]=d[j];ti[w]=ti[j];w+=1
            np_=w
        if op==1 or op==2: px[np_]=e+.35;d[np_]=1;ti[np_]=i+1;np_+=1
        if op==-1 or op==2: px[np_]=e-.05;d[np_]=-1;ti[np_]=i+1;np_+=1
        if np_>cb: cb=np_
        if dead and np_==0: break
    for j in range(np_):   # データが途中で終わる短縮日
        p=(c[n-1]-.05-px[j]) if d[j]>0 else (px[j]-c[n-1]-.35);pnl[0 if d[j]>0 else 1]+=p;T.append((T0+0.,d[j],p,float(n-1-ti[j])))
    return pnl,cb,worst
def cons(b): b=np.asarray(b);return int((b[1:]&b[:-1]).sum())
def main():
    A=Data('2025-12-31 23:59');D=A.D;days=D.index[(D.index>='2023-01-20')&(D.o.groupby(level=0).size()>0)];blk=blocked(A.t,events());u=pd.DatetimeIndex(A.t).tz_localize('Etc/UTC')
    i0=np.searchsorted(A.t,days.values.astype(A.t.dtype));i1=np.searchsorted(A.t,(days+pd.Timedelta('1D')).values.astype(A.t.dtype))
    ut=(pd.DatetimeIndex(A.t)-pd.Timedelta('7h')).tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').tz_convert('UTC');blk=blk|((ut.hour==0)&(ut.minute<=15))
    pv=D[['h','l','c']].shift();P={};TR={}
    for k in N:
        out=np.zeros((len(days),2));mx=0;tr=[];wo=np.zeros(len(days))
        for q,(d,a,b) in enumerate(zip(days,i0,i1)):
            at=D.atr[d]
            if b-a<400 or not np.isfinite(at): continue
            T=[(0.,0.,0.,0.)];p,cb,w=day(k,A.o[a:b],A.h[a:b],A.l[a:b],A.c[a:b],A.m[a:b],np.asarray(blk[a:b]),at,pv.h[d],pv.l[d],pv.c[d],CP[k],T,float(q));out[q]=p/(CP[k]*at);wo[q]=w/(CP[k]*at);mx=max(mx,cb);tr+=T[1:]
        P[k]=pd.DataFrame(out,days,['買','売']);t=np.array(tr);TR[k]=t;r=P[k].sum(axis=1);M=r.groupby(days.to_period('M')).sum();e=r.cumsum();w=t[:,2]>0;hs=t[:,3]
        print(f'■{k} {N[k]}');print(f'  負けの側: マイナス月 {(M<0).sum()}/{len(M)} 隣り合う {cons(M<0)}回 最悪月 {M.min():+.1f} 最大下落 {(e-e.cummax()).min():.1f} 最悪日 {r.min():+.2f}(含み損の最大 {wo.min():+.2f})')
        print(f'  合計(賭け単位) '+' '.join(f'{y}:{r[r.index.year==y].sum():+.1f}(買{P[k].買[r.index.year==y].sum():+.1f} 売{P[k].売[r.index.year==y].sum():+.1f})' for y in(2023,2024,2025)));print(f'  月{len(t)/len(M):.0f}回 勝率{w.mean()*100:.0f}% 平均pips 勝{t[w,2].mean()*10:+.0f} 負{t[~w,2].mean()*10:+.0f} 保有{hs.mean()/60:.1f}h 10秒未満0 同時{mx}')
    X=pd.DataFrame({k:v.sum(axis=1) for k,v in P.items()});X.to_pickle(S+'shape.pkl');M=X.groupby(X.index.to_period('M')).sum();print('月のマイナスの重なり: 8つ中マイナスの数の分布',(M<0).sum(axis=1).value_counts().sort_index().to_dict())
    r=X.mean(axis=1);m_=r.groupby(r.index.to_period('M')).sum();print('8つを均等に混ぜる: マイナス月',(m_<0).sum(),'/',len(m_),'隣り合う',cons(m_<0),'年',{y:round(r[r.index.year==y].sum(),1) for y in(2023,2024,2025)})
if __name__=='__main__': main()
