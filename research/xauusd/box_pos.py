"""T011 各ロジックの建玉を足ごとの持ち高に直し、仮説ごとに平均して保存する。XAU_TF=足。引数=決済の版。
0 元の個別決済 / 1 決済を外側の構造に替える(買い=1時間足の谷割れか4時間足の終値が前の4時間足の安値割れ、売り=投げの出尽くしか1時間足の前の高値超え)"""
from box import *
def build(v):
    b=Box();A,F=b.A,b.F;R=pickle.load(open(S+BX,'rb'));g=pd.Series(np.arange(len(A.t))).groupby(A.d.srv.dt.floor('15min')).first();gi=g.values;n=len(gi)
    if v==1:
        c=F['c'];xb=(c<F['Hsl1'])|(F['Qc']<F['Ql1']);xs=(c>F['Hh1'])|((F['clv']>.6)&(F['tr']>.9*F['a'])&(F['l']<=F['ll8']))   # 売り: 大きな足で安値を付けて下ひげ=投げの出尽くし
        nan=b.nan;no=np.zeros(len(c),bool)
        for z in b.th: z['ex']=np.nan_to_num(xb if z['sg']>0 else xs).astype(bool);z['tr']=nan
        b.sc={f:[(q[0],q[1],no,no) for q in s] for f,s in b.sc.items()}
    M=np.zeros((n,len(L)),np.float32);c_=np.zeros(len(L));o=[]
    for (i,j) in R:
        r=b.run(i,j);sg=b.th[i]['sg']
        if not len(r): continue
        s0,s1=np.searchsorted(gi,r[:,1]),np.searchsorted(gi,r[:,2]);w=np.minimum(sg/r[:,4],9);d=np.zeros(n+1);k=s1>s0;np.add.at(d,s0[k],w[k]);np.add.at(d,s1[k],-w[k]);M[:,i]+=np.cumsum(d)[:n];c_[i]+=1
        o.append(pd.DataFrame(dict(i=i,s=sg,t=A.t[r[:,1].astype(int)],R=r[:,3]/r[:,4],h=r[:,2]-r[:,1],p=r[:,3])))
    M/=np.maximum(c_,1);T=pd.concat(o);T['y']=np.where(T.t.dt.year<2025,'設計','2025');print(f'TF{TF} 版{v}',T.groupby(['s','y']).agg(R=('R','mean'),n=('R','size'),h=('h','mean')).round(3).to_string().replace('\n','\n   '))
    np.save(S+f'pos_{TF}_{v}.npy',M);np.savez(S+'grid.npz',i=gi,o=A.o[gi],t=g.index.values)
if __name__=='__main__': build(int(sys.argv[1]))
