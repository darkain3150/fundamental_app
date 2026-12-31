"""T017 ③毎月初めに、その時点までの口座の損益だけで取り出す(281+134+82)。④既存の当日の流れと合わせる。"""
from port3 import *
O=pickle.load(open(S+'box.pkl','rb'));old={}
for (i,j),r in O.items(): old.setdefault(i,[]).append(pd.Series(r[:,3]/r[:,4]).groupby(day[r[:,0].astype(int)]).sum().reindex(ds).fillna(0))
old=pd.DataFrame({('買' if L[i][0]=='B' else '売')+L[i][3]+L[i][1]+'旧':sum(v)/len(v) for i,v in old.items()})
T0,_=pickle.load(open(S+'t17_tr.pkl','rb'));new=pd.DataFrame({('買' if x[0]=='B' else '売')+x[2]:pd.Series(r[:,3]/r[:,4]).groupby(day[r[:,0].astype(int)]).sum().reindex(ds).fillna(0) for x,r in zip(N,T0) if len(r)})
A_={'追加216':new,'両方':pd.concat([old,new],axis=1)}
def pick(X,f,norm):
    """毎月、選んだ仮説を1R=scで同時に動かす。scは過去の合成のばらつきで日1Rにそろえる。"""
    o=pd.Series(0.,ds);nn=[]
    for k in ms[6:]:
        H=X[mon<k];w=f(H);q=mon==k;nn.append(int((w>0).sum()))
        if w.sum()>0: z=(H*w).sum(axis=1);z=z[z!=0];o[q]=(X[q]*w).sum(axis=1)/max(z.std(),1e-9) if norm and len(z)>30 else (X[q]*w).sum(axis=1)/w.sum()
    return o,int(np.median(nn))
nz=lambda H,k:((H!=0).sum()>=k)
def dd(H): c=H.cumsum();return (c.cummax()-c).max()
F_={'全部':lambda H:pd.Series(1.,H.columns),'利益>最大下落':lambda H:((H.sum()>dd(H))&nz(H,10)).astype(float),'利益>最大下落×2':lambda H:((H.sum()>2*dd(H))&nz(H,10)).astype(float),'利益>最大下落で直近3か月も黒字':lambda H:((H.sum()>dd(H))&nz(H,10)&(H.iloc[-63:].sum()>0)).astype(float),'上位20(利益/最大下落)':lambda H:((H.sum()/(dd(H)+1)).where(nz(H,10),-9).rank(ascending=False)<=20).astype(float)}
for a,X in A_.items():
    print('■',a,X.shape[1])
    for n,f in F_.items(): o,k=pick(X,f,1);rep(f'{n} 中央{k}本',o,'2023-07')
Q=pd.read_pickle(S+'streams2.pkl').reindex(ds).fillna(0);print('既存の流れ',list(Q.columns));OVER=('E5','C2L','週末PXの戻り')   # 日をまたぐ売買。R17に合わないので外す(T025で訂正。以前の値はこれを含む)
c=[x for x in Q.columns if '銀' not in x and x not in OVER];sd=Q[c].rolling(120,min_periods=30).std().shift();q=(Q[c]/sd).replace([np.inf,-np.inf],np.nan).clip(-5,5).fillna(0).mean(axis=1);rep('既存の流れだけ',q,'2023-07')
for a,X in A_.items():
    o,_=pick(X,F_['利益>最大下落'],1);rep(f'既存の流れ+{a}',q/q.std()+.5*o/o.std(),'2023-07')
