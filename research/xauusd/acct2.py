"""1件ずつ持つ考え方の口座計算。初期1000万円。UTC 00:00の有効証拠金で日次ライン、月初に+10%以上なら初期資金へ戻す(N10)。
保有中の最大逆行は、その取引がかかった全ての日のライン(低い方の基準)に当てる(厳しい側)。日をまたぐ時の基準は00:00の気配で値洗いする。"""
import numpy as np,pandas as pd,tk,os
DAY=86400000
def mids(ts):
    """ts(ミリ秒)時点までの最後の中値。"""
    o=np.full(len(ts),np.nan)
    for f in tk.weeks('2023-01-01'):
        w=pd.Timestamp(os.path.basename(f)[:10]).value//10**6
        if not((ts>=w)&(ts<w+10*DAY)).any(): continue
        t,a,b,_,_=tk.load(f);g=(ts>=t[0])&(ts<=t[-1]+3*DAY);k=np.searchsorted(t,ts[g],side='right')-1;o[g]=(a[k]+b[k])/2
    return o
def account(g,risk,mid0):
    B=1e7;base=1e7;day=None;ms=1e7;mon=None;M={};fail=0;dd=0;peak=1e7;wd=0
    for ti,to,q,mae,d,S in g[['ti','to','q','mae','d','S']].itertuples(index=False):
        def roll(x,eq):   # x の日へ進める
            nonlocal B,base,day,ms,mon,peak
            m=pd.Timestamp(x,unit='ms').strftime('%y-%m')
            if m!=mon:
                if mon: M[mon]=(eq/ms-1)*100
                if eq>=1.1e7 and eq==B: B=eq=1e7;peak=1e7
                mon=m;ms=eq
            day=x//DAY;base=eq
        if ti//DAY!=day: roll(ti,B)
        lot=min(30,np.floor(1e7*risk/100/(S/1000*15000)*100)/100)
        if lot<.01: continue
        y=lot*15;low=B+mae*y;lines=[base]
        if to//DAY!=day:
            z=mid0.get((to//DAY)*DAY);e=B+(d*(z-g_mid[ti])-400)*y if z==z else B
            roll(to,e);lines.append(base)
        wd=min(wd,(low/max(lines)-1)*100);fail+=(low<.95*max(lines))or(low<9e6);B+=q*y;peak=max(peak,B);dd=min(dd,(min(low,B)/peak-1)*100)
    M[mon]=(B/ms-1)*100;return M,int(fail),wd,dd
def judge(M):
    v=np.array(M);c=lambda f:any(f(v[i]) and f(v[i+1]) for i in range(len(v)-1))
    return dict(月数=len(v),達成=round((v>=2).mean()*100),平均=round(v.mean(),2),連続マイナス=c(lambda x:x<0),連続0台=c(lambda x:0<=x<1),混在=c(lambda x:x<1))
if __name__=='__main__':
    import sys;K,U=sys.argv[1:3];FS=sys.argv[3].split(',') if len(sys.argv)>3 else('r2b','r2c')
    Z=pd.concat([pd.read_parquet(os.environ['XAU_WORK']+f'/duka/{n}.pq',filters=[('k','==',K),('u','==',U)]) for n in FS]);Z[['ti','to']]=Z[['ti','to']].astype(np.int64);Z=Z[Z.ti<pd.Timestamp('2026-12-01').value//10**6].sort_values('ti')
    x=np.unique((Z.to//DAY*DAY).values);mid0=dict(zip(x,mids(x)));u=np.unique(Z.ti.values);g_mid=dict(zip(u,mids(u)))
    for r in map(float,(sys.argv[4] if len(sys.argv)>4 else ".25,.5").split(",")):
        M,f,w,dd=account(Z[Z.rep==-1],r,mid0);print('本物',r,[float(round(x,1)) for x in M.values()],'失格',f,'最悪日',round(w,2),'最大下落',round(dd,2),judge(list(M.values())))
        n=0;q=[]
        for k in range(30):
            M,f,w,dd=account(Z[Z.rep==k],r,mid0);J=judge(list(M.values()));q.append(J['平均']);n+=(f==0)and not J['連続マイナス'] and not J['連続0台'] and (J['平均']>=2 or J['達成']>=85)
        print('  ずらし30通り 月平均の中央',np.median(q).round(2),'最小/最大',min(q),max(q),'同じ例外ラインに届く数',n)
