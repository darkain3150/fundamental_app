"""複数の考え方を1つの口座で同時に持つ計算。考え方ごとに1件ずつ、重なりは許す。
有効証拠金の底は「その時の残高+持っている全取引の、それぞれの最大逆行の合計」で見る(同時に起きたとみなす厳しい側)。
UTC 00:00 の基準は、持ち高を00:00の中値で値洗いした有効証拠金。月初に+10%以上かつ持ち高なしなら初期資金へ戻す。
使い方: acct3.py 出力名,出力名 リスク% 考え方:向き 考え方:向き ..."""
import sys,os,numpy as np,pandas as pd,acct2
DAY=86400000
def load(FS,L,end=None):
    o=[]
    for n in FS:
        for k,u in L:
            try: o.append(pd.read_parquet(os.environ['XAU_WORK']+f'/duka/{n}.pq',filters=[('k','==',k),('u','==',u)]))
            except FileNotFoundError: pass
    Z=pd.concat(o);Z[['ti','to']]=Z[['ti','to']].astype(np.int64);return Z[Z.ti<pd.Timestamp(end).value//10**6] if end else Z
def account(g,risk,px):
    g=g.sort_values('ti');T=list(g[['ti','to','q','mae','d','S','k']].itertuples(index=False));ev=sorted([(t.to,0,i) for i,t in enumerate(T)]+[(t.ti,2,i) for i,t in enumerate(T)]+[(x,1,-1) for x in range((T[0].ti//DAY)*DAY,max(t.to for t in T)+1,DAY)])
    B=1e7;base=1e7;op={};ms=1e7;mon=None;M={};fail=0;wd=0;dd=0;pk=1e7;mx=0;mr=0;R=[]
    for x,c,i in ev:
        if c==1:
            e=B+sum((T[j].d*(px[x]-px[T[j].ti])-400)*y for j,y in op.items());m=pd.Timestamp(x,unit='ms').strftime('%y-%m')
            if m!=mon:
                if mon: M[mon]=(e/ms-1)*100
                if e>=1.1e7 and not op: B=e=1e7;pk=1e7
                mon=m;ms=e
            base=e
        elif c==2:
            lot=min(30,np.floor(1e7*risk/100/(T[i].S/1000*15000)*100)/100)
            if lot>=.01: op[i]=lot*15;mx=max(mx,len(op));mr=max(mr,sum(T[j].S*y for j,y in op.items())/1e5)
        elif i in op:
            low=B+sum(T[j].mae*y for j,y in op.items());wd=min(wd,(low/base-1)*100);dd=min(dd,(low/pk-1)*100);fail+=(low<.95*base)or(low<9e6)
            y=op.pop(i);B+=T[i].q*y;pk=max(pk,B);R.append((T[i].ti,T[i].to,T[i].q,T[i].q*y,T[i].d,T[i].k))
    M[mon]=(B/ms-1)*100;return M,int(fail),wd,dd,mx,mr,R   # 失格後の月の値は意味を持たない。失格が1以上なら不合格とだけ読む
def prices(Z):
    a=(Z.ti.min()//DAY)*DAY;x=np.unique(np.concatenate([Z.ti.values,np.arange(a,Z.to.max()+2*DAY,DAY)]));v=pd.Series(acct2.mids(x)).ffill().bfill().values;return dict(zip(x,v))   # 休場の00:00は直前の気配で値洗い
if __name__=='__main__':
    FS=sys.argv[1].split(',');L=[a.split(':') for a in sys.argv[3:]];Z=load(FS,L,'2026-12-01');px=prices(Z)
    for r in map(float,sys.argv[2].split(',')):
        M,f,w,dd,mx,mr,R=account(Z[Z.rep==-1],r,px);print('リスク',r,'月',{k:float(round(v,1)) for k,v in M.items()},'失格',f,'最悪日',round(w,2),'最大下落',round(dd,2),'同時',mx,'同時リスク%',round(mr,2),acct2.judge(list(M.values())))
        if (Z.rep>=0).sum()==0: continue   # 比較のない形(5巡目)
        J=[];n=0
        for k in range(30):
            M,f,*_=account(Z[Z.rep==k],r,px);j=acct2.judge(list(M.values()));J.append(j['平均']);n+=f==0 and not j['連続マイナス'] and not j['連続0台'] and(j['平均']>=2 or j['達成']>=85)
        print('  ずらし 月平均の中央',float(np.median(J)),'最大',float(max(J)),'同じ水準に届く数',n)
