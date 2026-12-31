"""T016 追加分と既存の箱を混ぜた口座。取り出し方は、その時点までに閉じた取引の口座の損益だけで決める(月初に更新)。"""
import io,contextlib,pickle
with contextlib.redirect_stdout(io.StringIO()):
    from box2 import *
    from goal import path,judge,z_,cdf
D_=pd.read_pickle(S+'box2_day.pkl');ds=D_.index;F=feats(Data('2025-12-31 23:59'));day=pd.DatetimeIndex(F['day']);O=pickle.load(open(S+'box.pkl','rb'));old={}
for (i,j),r in O.items(): old.setdefault(i,[]).append(pd.Series(r[:,3]/r[:,4]).groupby(day[r[:,0].astype(int)]).sum().reindex(ds).fillna(0))
old=pd.DataFrame({('買' if L[i][0]=='B' else '売')+L[i][3]+L[i][1]:sum(v)/len(v) for i,v in old.items()});sd2={x[2]:x[0] for x in L2};new=D_.rename(columns=lambda c:('買' if sd2[c]=='B' else '売')+c+'新');A_={'既存281':old,'追加分':new,'両方':pd.concat([old,new],axis=1)};mon=ds.to_period('M');ms=mon.unique()
def rep(nm,s,start='2023-07'):
    s=s[s.index.to_period('M')>=pd.Period(start)];M=s.groupby(s.index.to_period('M')).sum();e=s.cumsum();sc=s.std() or 1;u=(s/s.rolling(120,min_periods=20).std().shift().fillna(sc)).clip(-5,5);nd=u.groupby(u.index.to_period('M')).size().values;m_,lo,_=path(u.values,nd,.06,.0125,.0205,.065,.03,z_,cdf,0,1);j=judge(m_)
    print(f'  {nm:26s} マイナス月{(M<0).sum():2d}/{len(M)} 隣り合う{cons(M<0):2d} 最大下落/合計 {(e-e.cummax()).min():6.1f}/{s.sum():+6.1f} 年 '+' '.join(f'{y}:{s[s.index.year==y].sum():+.1f}' for y in(2023,2024,2025))+f' | 口座(到達型) 達成{j[0]*100:.0f}% 平均{j[1]*100:+.2f}% マイナス連続{int(j[2])} 0.x連続{int(j[3])} 最低{(lo-1)*100:.1f}%')
def alloc(X,f):
    o=pd.Series(0.,ds)
    for k in ms[6:]:
        w=f(X[mon<k]);q=mon==k
        if w.sum()>0: o[q]=(X[q]*w).sum(axis=1)/w.sum()
    return o
def f_all(H): return pd.Series(1.,H.columns)
def f_calm(H): M=H.groupby(H.index.to_period('M')).sum();c=H.cumsum();dd=(c.cummax()-c).max();return ((H.sum()>0)&(H.sum()>dd)&((H!=0).sum()>=10)).astype(float)   # これまでの利益が、これまでの最大下落より大きい
def f_mon(H): M=H.groupby(H.index.to_period('M')).sum().iloc[-6:];return ((M<0).sum()<=2).astype(float)*((H!=0).sum()>=10)*(M.sum()>0)   # 直近6か月でマイナス月が2以下
def f_new(H): M=H.groupby(H.index.to_period('M')).sum().iloc[-3:];return ((M.sum()>0)&((H!=0).sum()>=10)).astype(float)
if __name__=='__main__':
    for n,X in A_.items():
        print('■',n,X.shape[1],'本');
        for a,f in(('全部を均等',f_all),('利益>最大下落のものだけ',f_calm),('直近6か月でマイナス2以下',f_mon),('直近3か月が黒字',f_new)): rep(a,alloc(X,f))
        for side in '買売': rep(f'{side}だけ 利益>最大下落',alloc(X[[c for c in X if c[0]==side]],f_calm))
