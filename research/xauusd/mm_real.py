"""T/V: 利確幅=損切り幅の常時保有(実データ)と資金管理。1分足、往復コスト0.4$、R14の停止帯では新規を出さない。"""
import sys
from eng import *
from bets import *
from events import events,blocked
from crit import *
@njit(cache=True)
def always(o,h,l,atr,blk,um,wm,mode,be):
    """mode 1=追従(勝てば同方向、負ければ反対) -1=逆張り。be: 幅の半分まで進んだら建値へ。"""
    n=len(o);out=[];d=1;i=0
    while i<n-1:
        if atr[i]!=atr[i] or blk[i] or um[i]<=3: i+=1;continue
        w=wm*atr[i];e=o[i]+(.35 if d>0 else -.05);st=e-d*w;tg=e+d*(w+.05);mae=0.;j=i;x=np.nan;bed=False
        while j<n:
            hi=h[j] if d>0 else h[j]+.3;lo=l[j] if d>0 else l[j]+.3;op=o[j] if d>0 else o[j]+.3
            if d>0:
                if lo<=st: x=min(op,st)-(0 if bed else .05);break
                if hi>=tg: x=tg;break
                if be and hi>=e+w/2 and not bed: st=e+.05;bed=True
                mae=min(mae,lo-e)
            else:
                if hi>=st: x=max(op,st)+(0 if bed else .05);break
                if lo<=tg: x=tg;break
                if be and lo<=e-w/2 and not bed: st=e-.05;bed=True
                mae=min(mae,e-hi)
            j+=1
        if x!=x: break
        r=d*(x-e)/(w+.05);res=1 if r>.5 else(-1 if r<-.5 else 0);out.append((i,j,d,r,mae/(w+.05),res))
        up=res>=0;d=d if (up==(mode>0)) else -d;i=j+1
    return out
@njit(cache=True)
def acct(day,mon,R,mae,res,k,u,cap,guard):
    """取引順に口座を動かす。戻り値: 月次、失格したか、最低、最大リスク、累積"""
    s,z=new();eq=1.;wd=0.;e0=1.;dead=False;mn=1.;mx=0.;M=[];ms=1.;n=len(R)
    for i in range(n):
        if i>0 and mon[i]!=mon[i-1]:
            for q in range(mon[i]-mon[i-1]):
                M.append(eq/ms-1);ms=eq
            if eq>=1.1 and not dead: wd+=eq-1.;eq=1.;ms=1.
        if i==0 or day[i]!=day[i-1]: e0=eq
        if dead: continue
        lim=1e9
        if cap>0: lim=cap
        if guard: lim=min(lim,eq-.935,eq-e0*.97)
        U=int(np.floor(lim/u+1e-9)) if lim<1e8 else 10**9
        if U<1: continue
        b=min(want(k,s,z),U);mx=max(mx,b*u);w=eq+b*u*min(R[i],mae[i]);mn=min(mn,w)
        if w<e0*.95 or w<.9: dead=True
        eq+=b*u*R[i]
        if res[i]!=0: step(k,s,z,b,res[i]>0)
    M.append(eq/ms-1);return M,dead,mn,mx,eq+wd-1
KN=('等倍','倍賭け','分解MC','分解管理MC')
if __name__=='__main__':
    A=Data('2025-12-31 23:59');blk=blocked(A.t,events());atr=A.D.atr.reindex(pd.DatetimeIndex(A.day)).values;u=A.d.utc;um=(u.dt.hour*60+u.dt.minute).values
    for nm,md,be in(('追従',1,False),('逆張り',-1,False),('逆張り+途中決済',-1,True)):
        for wm in(.25,.5,1.):
            q=pd.DataFrame(always(A.o,A.h,A.l,atr,blk,um,wm,md,be),columns=['i','x','d','R','mae','res']);q['t']=A.t[q.i];q['xt']=u.values[q.x];y=q.t.dt.year;f=lambda g:f"{g.R.mean():+.3f}(t{g.R.mean()/g.R.std()*len(g)**.5:+.1f})"
            des=q[y<2025];print(f"■{nm} 幅{wm}ATR n{len(q)} 勝率{(q.res>0).sum()/(q.res!=0).sum()*100:.1f}% 設計{f(des)} "+' '.join(f'{a}:{f(g)}' for a,g in q.groupby(y))+f" 買{q.R[q.d>0].mean():+.3f} 売{q.R[q.d<0].mean():+.3f} 1分未満の決済{(q.x==q.i).mean()*100:.1f}%")
            xt=q.xt.dt;dy=(q.xt.values.astype('datetime64[D]').astype(np.int64));mo=(xt.year*12+xt.month).values.astype(np.int64)
            for un in(.0025,.005):
                print(f'  単位{un*100:.2f}% ',end='')
                for k in(0,2,3):
                    for gd in(False,True):
                        m,dd,mn,mx,tot=acct(dy,mo,q.R.values,q.mae.values,q.res.values.astype(np.int64),k,un,.03 if gd else 0.,gd);print(f"| {KN[k]}{'(上限あり)' if gd else ''} {'失格 ' if dd else ''}月平均{np.mean(m)*100:+.2f} 最低{mn*100-100:+.1f} 最大リスク{mx*100:.1f}%",end=' ')
                print()
