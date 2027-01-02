"""216巡目: 候補3の失格・停滞の確率を、続いた日の塊の引き直しで数える。決めごとは TICK_RESULTS.md。使い方: risk216.py 塊の日数[,…] 利益の倍率[,…] 本数"""
import sys,os,numpy as np,pandas as pd,rest203 as R
from numba import njit
K=15e-5
def data(i=2):
    h=R.base();z=np.load(os.environ.get('V2_SIG') or R.W+f'a203_{i}.npz');k=z['ms']//300000;g=h.reindex(k);ok=(k>=pd.Timestamp('2023-01-31').value//300000000000)&g.o.notna().values;k=k[ok];g=g[ok];w=z['w'][ok]*18/K;st=z['st'][ok]
    o=g.o.values*1000;yr=pd.to_datetime(k*300000,unit='ms').year;q=np.array([R.P90[str(y)]/2+50 for y in yr]);d=k*300000//86400000;s=np.flatnonzero(np.r_[True,d[1:]!=d[:-1]]);e=np.r_[s[1:],len(d)]
    hi=np.nanmax(np.c_[g.h.values*1000,o],1);lo=np.nanmin(np.c_[g.l.values*1000,o],1);return k,w,o,hi-o,lo-o,q,np.nan_to_num(g.fin.values*1000),np.r_[np.diff(o),0.],s,e,d[s],st
@njit(cache=True)
def path(ix,w,dO,up,dn,q,fin,s,e,cut,st,ping=False):
    """ix: 日の番号の並び。戻り値: 到達, 日次失格, 全体失格, 停滞(30日), 最低, 最悪の日, 連続マイナス月の最長, マイナス月"""
    E=100.;lot=0.;c=f1=f2=sg=0;lo=100.;wd=0.;idle=0.;mon=0.;nm=0;run=best=neg=nl=0;n=len(ix);new=False
    for a in range(n):
        D=ix[a];b0=E;s7=min(1.,max(0.,(E-93)/7));s7=min(s7,.5) if E>106 else s7;off=False;tr=False;jump=a>0 and ix[a-1]!=D-1
        if jump: lot=0.                                                              # 塊の継ぎ目: 持ち高を引き継がない
        for j in range(s[D],e[D]):
            if not off:
                t=np.floor(abs(w[j])*s7*100+1e-9)/100*np.sign(w[j])
                if st[j]: t=(np.sign(lot)*min(abs(lot),abs(t)) if t*lot>0 else 0.)
                if t!=lot: E-=abs(t-lot)*q[j]*K;lot=t;tr=True
                x=E+lot*(dn[j] if lot>0 else up[j])*K;g=b0*.965
                if E<=g or x<=g:                                                     # 始めに下回っていれば始値、足の中なら守りの値+滑り
                    E=min(E,g)-abs(lot)*q[j]*K;lot=0.;off=True;tr=True
            if lot!=0:
                y=E+lot*dO[j]*K-(lot*fin[j]*K if lot>0 else 0.)-abs(lot)*cut*K*0.;E=y
            lo=min(lo,E);wd=min(wd,E/b0-1)
            if E<b0*.95 or E<90:
                if E<90: f2+=1
                else: f1+=1
                mon+=E-b0;E=100.;b0=100.;lot=0.;off=True;s7=1.;new=True
            elif E>=108: mon+=E-b0;c+=1;E=100.;b0=100.;lot=0.;off=True;new=True
        mon+=E-b0
        idle=0. if tr or lot!=0 else idle+365.25/312
        if ping and idle>=20: E-=.01*q[s[D]]*2*K;idle=0.
        if E<94: nl+=1
        if idle>30: sg+=1;idle=0.;E=100.                                             # 30日取引なし=口座の終わり。新しい口座で続ける
        nm+=1
        if nm==26:
            if mon<0: neg+=1;run+=1;best=max(best,run)
            else: run=0
            mon=0.;nm=0
    return c,f1,f2,sg,lo-100,wd*100,best,neg,nl/n*100
if __name__=='__main__':
    L=[int(x) for x in sys.argv[1].split(',')];M=[float(x) for x in sys.argv[2].split(',')];B=int(sys.argv[3]);PG=len(sys.argv)>4;k,w,o,up,dn,q,fin,dO,s,e,D,st=data();n=len(s);Y=(D[-1]-D[0])/365.25;v=path(np.arange(n),w,dO,up,dn,q,fin,s,e,0.,st);print('元の並び 到達',v[0],'失格',v[1:3],'停滞',v[3],'最低',round(v[4],2),'最悪日',round(v[5],2),'連続マイナス',v[6],'マイナス月',v[7],'年数',round(Y,2),'日数',n,flush=True)
    p=w*dO*K-np.abs(np.diff(w,prepend=0))*q*K-np.where(w>0,w*fin*K,0)
    if B==0:
        h=R.base();x=np.abs(w*o*K/100);x=x[x>0];g=pd.Series(np.abs(h.o.values[1:]/h.c.values[:-1]-1)*100,pd.to_datetime(h.index[1:]*300000,unit='ms')).dropna();wk=np.r_[False,np.diff(g.index.values).astype('timedelta64[h]').astype(int)>12]
        print('値段が1%飛んだ時の損(%) 中央・99%点・最大',np.percentile(x,[50,99,100]).round(2),'| 日の基準から5%失う飛び幅(%) 最小・1%点・中央',np.percentile(5/x,[0,1,50]).round(2),'| 守り直前(残り1.5%)から',np.percentile(1.5/x,[0,1,50]).round(2));print('実際の始値の窓(%)',str(g.index[0].date()),'〜 平日 最大5',g[~wk].nlargest(5).round(2).tolist(),'週末・休日 最大5',g[wk].nlargest(5).round(2).tolist());return_=sys.exit()
    for m in M:
        # 平均の利益を m 倍に: 持っている向きへ一定の引き(持ち高1あたり)を入れる
        dr=(1-m)*p.sum()/np.abs(w*K).sum();d2=dO-np.sign(w)*dr
        for l in L:
            r=np.random.default_rng(216+l);V=[]
            for _ in range(B): a=r.integers(0,n-l+1,n//l+1);V.append(path((a[:,None]+np.arange(l)).ravel()[:n],w,d2,up,dn,q,fin,s,e,0.,st,PG))
            V=np.array(V);f=V[:,1]+V[:,2];yr=V[:,0]/Y;print('30日の取引あり' if PG else '',f'94割れの日 {V[:,8].mean():.1f}%',f'利益×{m} 塊{l}日 | 失格の出た道 {(f>0).mean()*100:.2f}% 年あたり {f.mean()/Y*100:.2f}%(日次 {V[:,1].sum():.0f}・全体 {V[:,2].sum():.0f}件) 停滞の道 {(V[:,3]>0).mean()*100:.2f}% 年 {V[:,3].mean()/Y*100:.2f}% | 最低 5%点 {np.percentile(V[:,4],5):.2f} 最小 {V[:,4].min():.2f} 94割れ {(V[:,4]<-6).mean()*100:.0f}% | 到達/年 平均 {yr.mean():.2f} 10%点 {np.percentile(yr,10):.2f} 3回以上 {(yr>=3).mean()*100:.0f}% | 連続マイナス月 中央 {np.median(V[:,6]):.0f} 90%点 {np.percentile(V[:,6],90):.0f}',flush=True)
