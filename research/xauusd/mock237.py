"""237巡目: 模擬の注文部分を、故障を入れて動かす。決めごとは TICK_RESULTS.md。使い方: mock237.py prep / base / run"""
import sys,os,glob,json,numpy as np,pandas as pd,rest203 as q,mockexec as M
W=q.W;O=W+'r237/';os.makedirs(O,exist_ok=True);G=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/cand3v3.json'));C=[float(G[k]) for k in('揺れ','群の守り%','日の守り倍','到達%','注文_今の倍','注文_日の基準の倍','注文_底','注文_群の損%','注文_上下の比')]
PER=dict(荒い月=('2025-10-01','2025-11-01'),十二月=('2026-12-02','2026-12-29 22:00'))
def prep():
    import fwd3,forward as f
    ms,st,S,dff,_=fwd3.signal(f.evts());n=(pd.to_datetime(ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('7h')).normalize();g=n.values.astype('datetime64[D]').astype(int);np.savez(O+'sig.npz',ms=ms,st=st,w=S['3版'],nt=np.where(np.r_[False,g[1:]!=g[:-1]],np.where(np.r_[0,n.dayofweek[:-1]]==2,3,1),0),rt=np.nan_to_num(np.r_[0,dff.reindex(n).values[:-1]].astype(float)))
    for nm,(a,b) in PER.items():
        a,b=(pd.Timestamp(v).value//10**6 for v in(a,b))
        if nm=='十二月': Z=[v[1:] for v in fwd3.ticks()]
        else: Z=[(u['t'].astype(np.int64),u['a'].astype(float),u['b'].astype(float)) for u in map(np.load,sorted(p for p in glob.glob(W+'duka/npz/2025-*.npz') if '.tmp' not in p and '2025-09-08'<=p.split('/')[-1][:10]<'2025-11-03'))]
        t,A,B=(np.concatenate([z[i] for z in Z]) for i in range(3));wk=(t//86400000+3)//7;md={int(v):float(np.median((A-B)[wk==v])) for v in np.unique(wk)};i=(t>=a)&(t<b);P=q.P90['2025' if nm=='荒い月' else '2026'];f0=min(md.values());lim=np.array([G['見送る広がり(前の週の中央の倍)']*md.get(int(v)-1,f0) for v in wk[i]]);np.savez(O+nm+'.npz',t=t[i],a=A[i],b=B[i],lim=lim,P=P);print(nm,int(i.sum()),'線',np.unique(lim).round(0))
def load(nm): z=np.load(O+nm+'.npz');s=np.load(O+'sig.npz');return z['t'],z['a'],z['b'],z['lim'],float(z['P']),s['ms'],s['w'],s['st'].astype(bool),s['nt'],s['rt']
def one(a):
    # 計算を軽くするため、0.2秒ごとの最初の気配だけを使う
    nm,f,c,k,sd=a;t,A,B,l,P,ms,w,st,nt,rt=load(nm);i=np.r_[True,np.diff(t//200)>0];t,A,B,l=t[i],A[i],B[i],l[i];return a,M.run(t,A,B,l,P,ms,w,st,nt,rt,C,f,c,k,sd)
def base():
    import acct230
    for nm in PER:
        t,A,B,l,P,ms,w,st,nt,rt=load(nm);X=np.zeros(26);X[0]=100;X[5]=-1;X[8]=9;X[12]=-1;X[14]=-1;X[16]=100;out=np.zeros((60,3));no=0
        q_=np.flatnonzero(np.r_[True,np.diff(t//86400000)!=0])
        for a_,b_ in zip(q_,np.r_[q_[1:],len(t)]):                       # 1日ずつ、時刻の順
            i=slice(a_,b_);v=l[a_]
            no=acct230.go(t[i],((A+B)/2)[i],np.maximum(A-B,P)[i]/2,v,ms,w,st,nt.astype(float),rt,X,out,no,np.array(C));assert no>=0
        print(nm,'別コード 累計',round(X[18]-100+sum(out[:no,1]-100),3),'到達',no-X[15],'最低',round(X[16]-100,3),'最悪日',round(X[17],4),'群',round(X[20],3),'| 模擬',one((nm,0.,0,0,0))[1],flush=True)
def go():
    from concurrent.futures import ProcessPoolExecutor
    J=[(nm,f,c,c,sd) for nm in PER for f,c in((0.,2),(.05,0),(.05,2),(.2,0),(.2,2)) for sd in range(10)]
    with ProcessPoolExecutor(2) as Q: R=pd.DataFrame([dict(期間=a[0],失敗=a[1],切断再起動=a[2],**r) for a,r in Q.map(one,J)])
    R.to_pickle(O+'run.pkl');g=R.groupby(['期間','失敗','切断再起動'],sort=False);print(g.agg(累計平均=('累計','mean'),累計最小=('累計','min'),最大=('累計','max'),二重=('二重','sum'),六秒=('六秒','sum'),触れた=('日次全体',lambda v:int((v>0).sum())),群=('群','min'),最悪日=('最悪日','min'),届いた=('注文に届いた','sum'),なし秒=('守りなし','mean'),なし最長=('守りなし最長','max'),不足秒=('守り不足','mean'),不足最長=('守り不足最長','max')).round(3).to_string())
def few():
    for sd in range(4): r=one(('荒い月',.2,2,2,sd))[1];print(sd,{k:float(r[k]) for k in('累計','二重','六秒','日次全体','群','最悪日','守りなし最長','守り不足','守り不足最長')},flush=True)
if __name__=='__main__': dict(few=few,prep=prep,base=base,run=go)[sys.argv[1]]()
