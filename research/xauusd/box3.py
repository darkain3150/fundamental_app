"""T017 追加分を1つずつ動かし月ごとの損益で見る(R29)。1仮説1日1回。"""
import logics2,sys
from logics3 import L3
import box2
from box2 import *
from feat3 import feats3
def allF(b):
    F=b.F;X=feats2(b.A,F);return {**F,**X,**feats3(b.A,F,X)}
def run_one(b,G,x,once=True,delay=0,cap=4.):
    F=b.F;nan=b.nan;en=np.nan_to_num(np.asarray(ev(x[4],G),float))>0;en=en&~(np.nan_to_num(P(en))>0)&b.ok
    sg=np.flatnonzero(en)
    if once and len(sg): d=F['day'][sg];sg=sg[np.r_[True,d[1:]!=d[:-1]]]
    md,px=(0,nan) if not x[5] else (1 if x[5][0]=='L' else 2,np.asarray(ev(x[5][2:],G),float));i0=F['i0']+delay
    r=sim(b.A.o,b.A.h,b.A.l,F['bar'],i0,sg,md,px,np.asarray(ev(x[6],G),float),np.asarray(ev(x[7],G),float) if x[7] else nan,np.nan_to_num(np.asarray(ev(x[8],G),float))>0,1 if x[0]=='B' else -1,b.last1,F['a'],cap);return np.array(r,float).reshape(-1,8),len(sg)
def table(b,L_,R):
    F=b.F;day=pd.DatetimeIndex(F['day']);ds=b.A.D.index[b.A.D.index>='2023-01-20'];mon=ds.to_period('M');rows=[];DR={}
    for x,(r,ns) in zip(L_,R):
        r=r[day[r[:,0].astype(int)]>=ds[0]];k=r[:,0].astype(int);s=pd.Series(r[:,3]/r[:,4]).groupby(day[k]).sum().reindex(ds).fillna(0);DR[x[2]]=s.values;M=s.groupby(mon).sum();e=s.cumsum();w=r[:,3]>0;y=s.groupby(ds.year).sum()
        rows.append(dict(売買='買' if x[0]=='B' else '売',考え方=x[1],仮説=x[2],なぜ=x[3],決済の理由=x[9],合図=ns,回数=len(r),y23=y[2023],y24=y[2024],y25=y[2025],計=s.sum(),マイナス月=int((M<0).sum()),隣り合う=cons(M<0),最悪月=M.min(),最大下落=(e-e.cummax()).min(),勝率=w.mean()*100 if len(r) else np.nan,勝pips=r[w,3].mean()*10 if w.any() else np.nan,負pips=r[~w,3].mean()*10 if (~w).any() else np.nan,保有h=(r[:,2]-r[:,1]).mean()/60 if len(r) else np.nan,引け決済=(r[:,5]==3).mean()*100 if len(r) else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(DR,index=ds)
if __name__=='__main__':
    n0=len(L2);L2.extend(L3);skel();b=Box();G=allF(b);R=[run_one(b,G,x) for x in L3];T,D_=table(b,L3,R);T.round(2).to_csv('box3_list.csv',index=False);D_.to_pickle(S+'box3_day.pkl');pickle.dump(R,open(S+'box3_tr.pkl','wb'))
    pd.set_option('display.width',230);pd.set_option('display.unicode.east_asian_width',True);print(T.sort_values('計',ascending=False)[['売買','仮説','合図','回数','y23','y24','y25','計','マイナス月','隣り合う','最大下落','勝率','勝pips','負pips','保有h']].round(1).to_string(index=False))
    print('本数',len(T),'黒字',(T.計>0).sum(),'3年とも',((T.y23>0)&(T.y24>0)&(T.y25>0)).sum(),'30回未満',(T.回数<30).sum());print(T.groupby('売買')[['y23','y24','y25','計','回数']].sum().round(1).to_string());print(T.groupby('考え方').size().to_dict())
